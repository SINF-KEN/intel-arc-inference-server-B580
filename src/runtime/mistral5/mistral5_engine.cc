#include "runtime/mistral5/mistral5_engine.h"

#include <algorithm>
#include <atomic>
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "common/bf16.h"
#include "common/chrome_trace.h"
#include "cpu/cpu_pick.h"
#include "kernels/kernels.h"
#include "l0/spin_wait.h"
#include "loader/lm_head_funnel.h"

namespace runtime::mistral5 {
namespace {

inline uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

constexpr uint32_t kArgmaxGroups = 256;

// The winning logit's share of the partition maxima bounds its full softmax
// share from above, before applying the request's sampling filters.
double draft_share(std::span<const float> scores) {
  const float best = *std::max_element(scores.begin(), scores.end());
  double mass = 0;
  for (float v : scores) mass += std::exp(v - best);
  return 1.0 / mass;
}

l0::Mem dev_alloc(l0::Context& ctx, size_t bytes) {
  return l0::Mem(ctx, l0::MemKind::Device, std::max<size_t>(bytes, 256), 256);
}

}  // namespace

Mistral5Engine::Mistral5Engine(l0::Context& ctx, loader::Mistral5LoadedModel model, uint32_t max_len)
    : ctx_(ctx),
      model_(std::move(model)),
      max_len_(max_len),
      queue_(ctx),
      fence_(queue_),
      imm_(l0::CmdList::immediate_async(ctx)) {
  if (model_.desc.dim > 4096)
    throw std::invalid_argument("Mistral 5 hidden dim exceeds wide-residual kernel SLM limit (4096)");
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const auto& opt = model_.plan.options;
  if (opt.cpu_threads > hw) throw std::invalid_argument("Mistral 5 CPU thread count exceeds hardware threads");
  // Default to physical cores with worker threads pinned one-per-core without altering caller thread affinity.
  const unsigned threads = opt.cpu_threads ? opt.cpu_threads : std::max(1u, cpu::physical_cores());
  cpu_pool_ = std::make_unique<cpu::Pool>(threads, cpu::pick_cpus(), false);
  cpu_isa_ = cpu::best_isa();
  if (common::chrome_trace::enabled()) {
    gpu_trace_ = std::make_unique<l0::GpuTraceRing>(ctx_, common::chrome_trace::kTidGpuCompute);
  }
  load_kernels();
  alloc_state();
  reset();
}

Mistral5Engine::~Mistral5Engine() {
  if (gpu_trace_) {
    imm_.host_synchronize();
    gpu_trace_->drain();
  }
}

void Mistral5Engine::trace_launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, const char* cat,
                                  const char* name, uint32_t rows, uint64_t flow_in, uint64_t flow_out) {
  if (!gpu_trace_) {
    imm_.launch(k, gx, gy, gz);
    return;
  }
  char args[128];
  if (trace_block_ >= 0) {
    std::snprintf(args, sizeof(args), "\"block\":%d,\"rows\":%u,\"grid\":\"%ux%ux%u\"", trace_block_, rows, gx, gy, gz);
  } else {
    std::snprintf(args, sizeof(args), "\"rows\":%u,\"grid\":\"%ux%ux%u\"", rows, gx, gy, gz);
  }
  ze_event_handle_t ev = gpu_trace_->acquire(cat, name, args, flow_in, flow_out);
  imm_.launch_ev(k, gx, gy, gz, ev);
}

void Mistral5Engine::trace_copy(void* dst, const void* src, size_t bytes, const char* name, uint64_t flow_in,
                                uint64_t flow_out) {
  if (!gpu_trace_) {
    imm_.copy(dst, src, bytes);
    return;
  }
  char args[96];
  if (trace_block_ >= 0) std::snprintf(args, sizeof(args), "\"block\":%d,\"bytes\":%zu", trace_block_, bytes);
  else std::snprintf(args, sizeof(args), "\"bytes\":%zu", bytes);
  ze_event_handle_t ev = gpu_trace_->acquire("copy", name, args, flow_in, flow_out);
  imm_.copy(dst, src, bytes, ev);
}

void Mistral5Engine::trace_fill(void* dst, uint32_t pattern, size_t bytes, const char* name, uint64_t flow_out) {
  if (!gpu_trace_) {
    imm_.fill(dst, pattern, bytes);
    return;
  }
  char args[96];
  if (trace_block_ >= 0) std::snprintf(args, sizeof(args), "\"block\":%d,\"bytes\":%zu", trace_block_, bytes);
  else std::snprintf(args, sizeof(args), "\"bytes\":%zu", bytes);
  ze_event_handle_t ev = gpu_trace_->acquire("fill", name, args, 0, flow_out);
  imm_.fill(dst, pattern, bytes, ev);
}

void Mistral5Engine::trace_drain() {
  if (gpu_trace_) gpu_trace_->drain();
}

void Mistral5Engine::load_kernels() {
  mod_wide_ = std::make_unique<l0::Module>(ctx_, kernels::path("m5_wide_res"));
  mod_gdp_ = std::make_unique<l0::Module>(ctx_, kernels::path("m5_gdp"));
  mod_dsa_ = std::make_unique<l0::Module>(ctx_, kernels::path("m5_dsa"));
  mod_moe_ = std::make_unique<l0::Module>(ctx_, kernels::path("m5_moe"));
  mod_lin_ = std::make_unique<l0::Module>(ctx_, kernels::path("m5_linear"));

  k_wide_init_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_wide_init"));
  k_wide_init_->group_size(256);
  k_wide_read_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_wide_read_norm"));
  k_wide_read_->group_size(256);
  k_wide_write_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_wide_write_f32"));
  k_wide_write_->group_size(256);
  k_shortcut_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_shortcut"));
  k_shortcut_->group_size(256);
  k_rmsnorm_add_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_rmsnorm_f32_add"));
  k_rmsnorm_add_->group_size(256);
  k_clamped_relu2_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_clamped_relu2"));
  k_clamped_relu2_->group_size(256);
  k_f32_to_bf16_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_f32_to_bf16"));
  k_f32_to_bf16_->group_size(256);

  k_gdp_conv_ = std::make_unique<l0::Kernel>(mod_gdp_->kernel("m5_gdp_conv1d"));
  k_gdp_conv_->group_size(256);
  k_gdp_step_ = std::make_unique<l0::Kernel>(mod_gdp_->kernel("m5_gdp_step"));
  k_gdp_step_->group_size(256);

  k_dsa_ln_ = std::make_unique<l0::Kernel>(mod_dsa_->kernel("m5_dsa_layernorm"));
  k_dsa_ln_->group_size(256);
  k_dsa_idx_k_ = std::make_unique<l0::Kernel>(mod_dsa_->kernel("m5_dsa_idx_k_store"));
  k_dsa_idx_k_->group_size(128);
  k_dsa_kv_store_ = std::make_unique<l0::Kernel>(mod_dsa_->kernel("m5_dsa_kv_store"));
  k_dsa_kv_store_->group_size(256);
  k_dsa_idx_score_ = std::make_unique<l0::Kernel>(mod_dsa_->kernel("m5_dsa_idx_score"));
  k_dsa_idx_score_->group_size(256);
  k_dsa_attn_ = std::make_unique<l0::Kernel>(mod_dsa_->kernel("m5_dsa_attn"));
  k_dsa_attn_->group_size(256);

  k_route_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_route"));
  k_route_->group_size(256);
  k_vram_union_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_vram_union"));
  k_vram_union_->group_size(256);
  k_exp_w1_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_mxfp4_expert_w1_union"));
  k_exp_w1_->group_size(64);
  k_exp_w2_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_mxfp4_expert_w2_union"));
  k_exp_w2_->group_size(64);
  k_exp_w2_combine_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_mxfp4_expert_w2_combine"));
  k_exp_w2_combine_->group_size(64);

  k_linear_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_linear"));
  k_linear_->group_size(64);
  k_dpas_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_dpas"));
  k_dpas_->group_size(64);
  k_mtp_input_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_mtp_input"));
  k_mtp_input_->group_size(256);
  k_gemv_bf16_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_gemv_bf16"));
  k_gemv_bf16_->group_size(64);
  k_argmax_s1_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_argmax_s1"));
  k_argmax_s1_->group_size(256);
  k_argmax_s2_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_argmax_s2"));
  k_argmax_s2_->group_size(256);
  if (model_.plan.options.funnel_head) {
    k_funnel_topk_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_funnel_topk"));
    k_funnel_topk_->group_size(256);
    for (uint32_t m = 0; m < 4; ++m) {
      mod_funnel_q2_[m] = std::make_unique<l0::Module>(ctx_, kernels::path("m5_funnel_q2_M" + std::to_string(m + 1)));
      k_funnel_q2_[m] = std::make_unique<l0::Kernel>(mod_funnel_q2_[m]->kernel("gemv_q2_funnel"));
      k_funnel_q2_[m]->group_size(64);
    }
  } else if (model_.draft_head.q2_weight.ptr()) {
    k_funnel_topk_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_funnel_topk"));
    k_funnel_topk_->group_size(256);
    k_rescore_i8_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_lm_head_rescore_i8"));
    k_rescore_i8_->group_size(64);
    k_draft_select_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_draft_select"));
    k_draft_select_->group_size(256);
    mod_funnel_q2_[0] = std::make_unique<l0::Module>(ctx_, kernels::path("m5_funnel_q2_M1"));
    k_funnel_q2_[0] = std::make_unique<l0::Kernel>(mod_funnel_q2_[0]->kernel("gemv_q2_funnel"));
    k_funnel_q2_[0]->group_size(64);
  }
}

void Mistral5Engine::alloc_state() {
  const auto& d = model_.desc;
  const uint32_t verify = max_drafts() + 1;
  gdp_slots_ = verify;
  capacity_ = std::max(verify, model_.plan.options.chunk);
  conv_bytes_ = size_t(d.gdp_conv_k - 1) * d.gdp_conv_dim() * 2;
  rec_bytes_ = size_t(d.gdp_v_heads) * d.gdp_k_dim * d.gdp_v_dim * sizeof(float);
  for (uint32_t i = 0; i < d.gdp_layers; ++i) {
    gdp_conv_state_.push_back(dev_alloc(ctx_, verify * conv_bytes_));
    gdp_rec_state_.push_back(dev_alloc(ctx_, verify * rec_bytes_));
  }

  for (uint32_t i = 0; i < d.dsa_layers + (max_drafts() != 0); ++i) {
    dsa_kv_cache_.push_back(dev_alloc(ctx_, size_t(max_len_) * 2 * d.dsa_kv_dim() * 2));
    dsa_idx_k_cache_.push_back(dev_alloc(ctx_, size_t(max_len_) * d.idx_dim * 2));
  }

  auto mk = [&](l0::Mem& m, size_t bytes) {
    l0::Mem tmp = dev_alloc(ctx_, capacity_ * bytes);
    m.swap(tmp);
  };
  mk(d_embed_, size_t(d.dim) * 2);
  mk(d_streams_, size_t(d.num_residuals) * d.dim * 2);
  mk(d_h_attn_, size_t(d.dim) * 2);
  mk(d_h_shortcut_, size_t(d.dim) * 2);
  mk(d_h_ffn_, size_t(d.dim) * 2);
  mk(d_qkvg_f32_, size_t(std::max(d.gdp_qkvg_dim(), d.hidden_dim)) * sizeof(float));
  mk(d_qkv_conv_bf16_, size_t(d.gdp_conv_dim()) * 2);
  mk(d_decay_beta_f32_, size_t(d.gdp_decay_beta_dim()) * sizeof(float));
  mk(d_mixer_o_bf16_, size_t(std::max(d.gdp_out_dim(), d.dsa_q_dim())) * 2);
  mk(d_mixer_out_f32_, size_t(d.dim) * sizeof(float));
  mk(d_idx_q_in_, size_t(d.dim) * 2);
  mk(d_idx_q_f32_, size_t(d.idx_heads) * d.idx_dim * sizeof(float));
  mk(d_idx_k_f32_, size_t(d.idx_dim) * sizeof(float));
  mk(d_idx_w_f32_, size_t(d.idx_heads) * sizeof(float));
  idx_batch_cap_ = std::max(1u, std::min(capacity_, uint32_t((16ULL << 20) / (size_t(max_len_) * sizeof(float)))));
  l0::Mem scores = dev_alloc(ctx_, size_t(idx_batch_cap_) * max_len_ * sizeof(float));
  scores.swap(d_idx_scores_f32_);
  mk(d_topk_idx_, size_t(d.idx_topk) * sizeof(int32_t));
  mk(d_ffn_h_f32_, size_t(d.hidden_dim) * sizeof(float));
  mk(d_ffn_h_bf16_, size_t(d.hidden_dim) * 2);
  mk(d_ffn_out_f32_, size_t(d.dim) * sizeof(float));
  mk(d_route_logits_, size_t(d.num_experts) * sizeof(float));
  const size_t stepA_bytes = size_t(d.top_k) * (sizeof(uint32_t) + sizeof(float)) +
                             size_t(d.expert_latent) * sizeof(float);
  mk(d_stepA_pack_, stepA_bytes);
  mk(d_latent_bf16_, size_t(d.expert_latent) * 2);
  mk(d_exp_h_bf16_, size_t(d.top_k) * d.expert_inter * 2);
  mk(d_gpu_y_f32_, size_t(d.expert_latent) * sizeof(float));
  mk(d_cpu_y_f32_, size_t(d.expert_latent) * sizeof(float));
  mk(d_routed_norm_bf16_, size_t(d.expert_latent) * 2);
  mk(d_routed_out_f32_, size_t(d.dim) * sizeof(float));
  l0::Mem logits = dev_alloc(ctx_, size_t(verify) * d.vocab * sizeof(float));
  logits.swap(d_logits_f32_);
  l0::Mem hidden = dev_alloc(ctx_, size_t(capacity_ + 1) * d.dim * 2);
  hidden.swap(d_hidden_);
  if (max_drafts()) {
    mk(d_mtp_input_, size_t(d.dim) * 4);
    mk(d_mtp_proj_, size_t(d.dim) * 4);
    mk(d_mtp_hidden_, size_t(d.dim) * 2);
  }
  mk(d_arg_ids_, kArgmaxGroups * sizeof(uint32_t));
  mk(d_arg_vals_, kArgmaxGroups * sizeof(float));
  mk(d_arg_out_, sizeof(uint32_t));
  if (model_.plan.options.funnel_head) {
    l0::Mem fi = dev_alloc(ctx_, size_t(verify) * 1024 * sizeof(uint32_t));
    fi.swap(d_funnel_ids_);
    l0::Mem fv = dev_alloc(ctx_, size_t(verify) * 1024 * sizeof(float));
    fv.swap(d_funnel_vals_);
    l0::Mem hfx(ctx_, l0::MemKind::Host, size_t(verify) * d.dim * sizeof(uint16_t), 64);
    h_funnel_x_usm_.swap(hfx);
    l0::Mem hfi(ctx_, l0::MemKind::Host, size_t(verify) * 1024 * sizeof(uint32_t), 64);
    h_funnel_ids_usm_.swap(hfi);
    l0::Mem hfv(ctx_, l0::MemKind::Host, size_t(verify) * 1024 * sizeof(float), 64);
    h_funnel_vals_usm_.swap(hfv);
  } else if (model_.draft_head.q2_weight.ptr()) {
    l0::Mem fi = dev_alloc(ctx_, 1024 * sizeof(uint32_t));
    fi.swap(d_funnel_ids_);
    l0::Mem fv = dev_alloc(ctx_, 1024 * sizeof(float));
    fv.swap(d_funnel_vals_);
    l0::Mem hfi(ctx_, l0::MemKind::Host, 1024 * sizeof(uint32_t), 64);
    h_funnel_ids_usm_.swap(hfi);
    l0::Mem hfv(ctx_, l0::MemKind::Host, kDraftRescoreCands * sizeof(float), 64);
    h_funnel_vals_usm_.swap(hfv);
  }

  cpu_rows_.resize(capacity_);
  {
    l0::Mem he(ctx_, l0::MemKind::Host, capacity_ * size_t(d.dim) * sizeof(uint16_t), 64);
    h_embed_usm_.swap(he);
    l0::Mem hs(ctx_, l0::MemKind::Host, capacity_ * stepA_bytes + 64, 64);
    h_stepA_usm_.swap(hs);
    const size_t n_slots = (d.moe_layers + 1) * capacity_;
    l0::Mem hy(ctx_, l0::MemKind::Host, n_slots * d.expert_latent * sizeof(float), 64);
    h_cpu_y_usm_.swap(hy);
    l0::Mem hn(ctx_, l0::MemKind::Host, 64, 64);
    h_next_id_usm_.swap(hn);
    for (int s = 0; s < 2; ++s) {
      l0::Mem hl(ctx_, l0::MemKind::Host, size_t(d.vocab) * sizeof(float), 64);
      h_logits_usm_[s].swap(hl);
    }
  }
  h_idx_scores_.resize(size_t(idx_batch_cap_) * max_len_);
  h_topk_idx_.resize(size_t(idx_batch_cap_) * d.idx_topk);
  route_counts_.assign(d.total_routed_experts(), 0);
}

void Mistral5Engine::reset() {
  for (auto& m : gdp_conv_state_) imm_.fill(m.ptr(), 0, conv_bytes_);
  for (auto& m : gdp_rec_state_) imm_.fill(m.ptr(), 0, rec_bytes_);
  if (max_drafts()) {
    imm_.fill(dsa_kv_cache_.back().ptr(), 0, model_.desc.dsa_kv_dim() * 4);
    imm_.fill(dsa_idx_k_cache_.back().ptr(), 0, model_.desc.idx_dim * 2);
  }
  imm_.host_synchronize();
  trace_drain();
  pos_ = 0;
  pending_ = 0;
  gdp_slot_ = 0;
  verify_gdp_slot_ = 0;
  funnel_scores_valid_ = false;
  prefetched_row_ = -1;
  draft_cands_valid_ = false;
}

void Mistral5Engine::linear(const loader::M5Linear& lin, const void* x, void* out, uint32_t rows, bool split,
                            const char* label) {
  const bool i4 = lin.kind == model::M5DenseWeights::Int4;
  // Wide INT4 projections (gdp_wqkv_gate N=18432, lm_head) saturate all Xe-cores without a 4-way
  // K-split barrier and cut x-vector reloads 4x. Depends only on N so M=1/M=4/M=32 match bitwise.
  split = (i4 && lin.N <= 8192) || (!i4 && split && lin.N <= 12288);
  auto& k = dpas_ ? *k_dpas_ : *k_linear_;
  k.arg_ptr(0, lin.weight.ptr());
  k.arg_ptr(1, i4 ? lin.weight.ptr() : lin.scales.ptr());
  k.arg_ptr(2, x);
  k.arg_ptr(3, out);
  k.arg(4, lin.K);
  k.arg(5, lin.N);
  k.arg(6, rows);
  k.arg(7, uint32_t(i4));
  if (!dpas_) k.arg(8, uint32_t(split));
  trace_launch(k, lin.N / (!dpas_ && split ? 16 : 64), cdiv(rows, dpas_ ? 8 : 4), 1, "linear", label, rows);
}

void Mistral5Engine::bf16_linear(const loader::M5Bf16Linear& lin, const void* x, void* out, uint32_t rows,
                                 const char* label) {
  k_gemv_bf16_->arg_ptr(0, lin.weight.ptr());
  k_gemv_bf16_->arg_ptr(1, x);
  k_gemv_bf16_->arg_ptr(2, out);
  k_gemv_bf16_->arg(3, lin.K);
  k_gemv_bf16_->arg(4, lin.N);
  trace_launch(*k_gemv_bf16_, cdiv(lin.N, 4), rows, 1, "linear", label, rows);
}

void Mistral5Engine::read_norm(const l0::Mem& read, const l0::Mem& norm, void* dst, uint32_t rows, const char* label) {
  const auto& d = model_.desc;
  k_wide_read_->arg_ptr(0, d_streams_.ptr());
  k_wide_read_->arg_ptr(1, read.ptr());
  k_wide_read_->arg_ptr(2, norm.ptr());
  k_wide_read_->arg_ptr(3, dst);
  k_wide_read_->arg(4, d.dim);
  k_wide_read_->arg(5, d.norm_eps);
  trace_launch(*k_wide_read_, 1, rows, 1, "wide_res", label, rows);
}

void Mistral5Engine::wide_write(const loader::M5WideConn& conn, const l0::Mem& update, bool extra, uint32_t rows,
                                const char* label) {
  const auto& d = model_.desc;
  k_wide_write_->arg_ptr(0, d_streams_.ptr());
  k_wide_write_->arg_ptr(1, update.ptr());
  k_wide_write_->arg_ptr(2, d_ffn_out_f32_.ptr());
  k_wide_write_->arg(3, uint32_t(extra));
  k_wide_write_->arg_ptr(4, conn.write_logit.ptr());
  k_wide_write_->arg_ptr(5, conn.ret_logit.ptr());
  k_wide_write_->arg(6, d.dim);
  k_wide_write_->arg(7, d.max_forget);
  trace_launch(*k_wide_write_, cdiv(d.dim, 256), rows, 1, "wide_res", label, rows);
}

void Mistral5Engine::run_mixer(const loader::M5BlockWeights& bw, uint32_t pos, uint32_t rows, bool kv_only) {
  auto& cl = imm_;
  const auto& d = model_.desc;
  if (bw.spec.mixer == model::M5MixerKind::Gdp) {
    // 1) wqkv_gate [3072 -> 18432], w_decay_beta [3072 -> 96]
    linear(bw.gdp.wqkv_gate, d_h_attn_.ptr(), d_qkvg_f32_.ptr(), rows, false, "gdp_wqkv_gate");
    bf16_linear(bw.gdp.w_decay_beta, d_h_attn_.ptr(), d_decay_beta_f32_.ptr(), rows, "gdp_w_decay_beta");

    // 2) width-4 causal conv1d + SiLU on [q | k | v] (16,896 channels)
    const uint32_t cdim = d.gdp_conv_dim();
    k_gdp_conv_->arg_ptr(0, d_qkvg_f32_.ptr());
    k_gdp_conv_->arg_ptr(1, bw.gdp.conv_w.ptr());
    k_gdp_conv_->arg_ptr(2, gdp_conv_state_[bw.spec.gdp_idx].ptr());
    k_gdp_conv_->arg_ptr(3, d_qkv_conv_bf16_.ptr());
    k_gdp_conv_->arg(4, cdim);
    k_gdp_conv_->arg(5, rows);
    k_gdp_conv_->arg(6, uint32_t(verifying_));
    k_gdp_conv_->arg(7, gdp_slot_);
    k_gdp_conv_->arg(8, gdp_slots_);
    trace_launch(*k_gdp_conv_, cdiv(cdim, 256), 1, 1, "mixer_gdp", "m5_gdp_conv1d", rows);

    // 3) 3-step Householder GDP recurrence + fused gate-before-norm o_norm
    k_gdp_step_->arg_ptr(0, d_qkv_conv_bf16_.ptr());
    k_gdp_step_->arg_ptr(1, d_qkvg_f32_.ptr());
    k_gdp_step_->arg_ptr(2, d_decay_beta_f32_.ptr());
    k_gdp_step_->arg_ptr(3, bw.gdp.A_log.ptr());
    k_gdp_step_->arg_ptr(4, bw.gdp.dt_bias.ptr());
    k_gdp_step_->arg_ptr(5, bw.gdp.o_norm_w.ptr());
    k_gdp_step_->arg_ptr(6, gdp_rec_state_[bw.spec.gdp_idx].ptr());
    k_gdp_step_->arg_ptr(7, d_mixer_o_bf16_.ptr());
    k_gdp_step_->arg(8, d.norm_eps);
    k_gdp_step_->arg(9, rows);
    k_gdp_step_->arg(10, uint32_t(verifying_));
    k_gdp_step_->arg(11, gdp_slot_);
    k_gdp_step_->arg(12, gdp_slots_);
    trace_launch(*k_gdp_step_, d.gdp_v_heads, 1, 1, "mixer_gdp", "m5_gdp_step", rows);

    // 4) wo [1536 -> 3072]
    linear(bw.gdp.wo, d_mixer_o_bf16_.ptr(), d_mixer_out_f32_.ptr(), rows, true, "gdp_wo");
  } else {
    // DSA Sparse MQA + Lightning Indexer
    const uint32_t di = bw.spec.dsa_idx;
    // MTP row p holds (hidden[p-1], embedding[p]). Row zero has no pair.
    const uint32_t skip = di == d.dsa_layers;
    auto* kv = dsa_kv_cache_[di].as<uint16_t>() + skip * 2 * d.dsa_kv_dim();
    auto* keys = dsa_idx_k_cache_[di].as<uint16_t>() + skip * d.idx_dim;

    // 1) wqkv [3072 -> 4608] + store [K | V] into kv_cache[pos]
    linear(bw.dsa.wqkv, d_h_attn_.ptr(), d_qkvg_f32_.ptr(), rows, true, "dsa_wqkv");
    k_dsa_kv_store_->arg_ptr(0, d_qkvg_f32_.ptr());
    k_dsa_kv_store_->arg_ptr(1, dsa_kv_cache_[di].ptr());
    k_dsa_kv_store_->arg(2, pos);
    trace_launch(*k_dsa_kv_store_, 1, rows, 1, "mixer_dsa", "m5_dsa_kv_store", rows);

    // 2) Always update indexer K cache at pos (even for seq_len <= 2048 so future sparse steps have every K!)
    bf16_linear(bw.dsa.idx_wk, d_h_attn_.ptr(), d_idx_k_f32_.ptr(), rows, "dsa_idx_wk");
    k_dsa_idx_k_->arg_ptr(0, d_idx_k_f32_.ptr());
    k_dsa_idx_k_->arg_ptr(1, bw.dsa.idx_k_norm_w.ptr());
    k_dsa_idx_k_->arg_ptr(2, bw.dsa.idx_k_norm_b.ptr());
    k_dsa_idx_k_->arg_ptr(3, dsa_idx_k_cache_[di].ptr());
    k_dsa_idx_k_->arg(4, pos);
    k_dsa_idx_k_->arg(5, d.idx_norm_eps);
    trace_launch(*k_dsa_idx_k_, 1, rows, 1, "mixer_dsa", "m5_dsa_idx_k_store", rows);
    if (kv_only) return;

    const uint32_t first = pos + 1 - skip;
    const uint32_t dense = first > d.idx_topk ? 0 : std::min(rows, d.idx_topk - first + 1);
    auto attention = [&](uint32_t row, uint32_t n, bool sparse) {
      k_dsa_attn_->arg_ptr(0, d_qkvg_f32_.as<float>() + row * d.dsa_qkv_dim());
      k_dsa_attn_->arg_ptr(1, kv);
      k_dsa_attn_->arg_ptr(2, d_topk_idx_.ptr());
      k_dsa_attn_->arg_ptr(3, d_mixer_o_bf16_.as<uint16_t>() + row * d.dsa_q_dim());
      k_dsa_attn_->arg(4, sparse ? d.idx_topk : first);
      k_dsa_attn_->arg(5, uint32_t(sparse));
      trace_launch(*k_dsa_attn_, d.dsa_q_heads, n, 1, "mixer_dsa", sparse ? "m5_dsa_attn_sparse" : "m5_dsa_attn_dense",
                   n);
    };
    if (dense) attention(0, dense, false);
    for (uint32_t row0 = dense; row0 < rows; row0 += idx_batch_cap_) {
      const uint32_t nb = std::min(idx_batch_cap_, rows - row0);
      const uint32_t seq0 = first + row0;
      const uint32_t stride = seq0 + nb - 1;
      // Batch q_input_norm -> wq_b, weights_proj -> scores across all `nb` sparse rows (1 GPU sync instead of nb).
      k_dsa_ln_->arg_ptr(0, d_h_attn_.as<uint16_t>() + size_t(row0) * d.dim);
      k_dsa_ln_->arg_ptr(1, bw.dsa.idx_q_norm_w.ptr());
      k_dsa_ln_->arg_ptr(2, bw.dsa.idx_q_norm_b.ptr());
      k_dsa_ln_->arg_ptr(3, d_idx_q_in_.ptr());
      k_dsa_ln_->arg(4, d.dim);
      k_dsa_ln_->arg(5, d.idx_norm_eps);
      trace_launch(*k_dsa_ln_, 1, nb, 1, "mixer_dsa", "m5_dsa_layernorm", nb);

      bf16_linear(bw.dsa.idx_wq_b, d_idx_q_in_.ptr(), d_idx_q_f32_.ptr(), nb, "dsa_idx_wq_b");
      bf16_linear(bw.dsa.idx_wproj, d_h_attn_.as<uint16_t>() + size_t(row0) * d.dim, d_idx_w_f32_.ptr(), nb,
                  "dsa_idx_wproj");

      k_dsa_idx_score_->arg_ptr(0, d_idx_q_f32_.ptr());
      k_dsa_idx_score_->arg_ptr(1, d_idx_w_f32_.ptr());
      k_dsa_idx_score_->arg_ptr(2, keys);
      k_dsa_idx_score_->arg_ptr(3, d_idx_scores_f32_.ptr());
      k_dsa_idx_score_->arg(4, seq0);
      k_dsa_idx_score_->arg(5, stride);
      trace_launch(*k_dsa_idx_score_, cdiv(stride, 16), nb, 1, "mixer_dsa", "m5_dsa_idx_score", nb);

      trace_copy(h_idx_scores_.data(), d_idx_scores_f32_.ptr(), size_t(nb) * stride * sizeof(float),
                 "copy_dsa_scores_d2h");
      {
        common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "sync",
                                            "dsa_idx_sync");
        cl.host_synchronize();
      }
      trace_drain();

      // Exact top-2048 positions per row (parallelized across CPU pool when nb > 1).
      {
        common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "cpu",
                                            "dsa_idx_topk_cpu");
        auto select_row = [&](uint32_t r) {
          const uint32_t seq_len = seq0 + r;
          const float* sc = h_idx_scores_.data() + size_t(r) * stride;
          thread_local std::vector<int32_t> idx;
          idx.resize(seq_len);
          std::iota(idx.begin(), idx.end(), 0);
          std::nth_element(idx.begin(), idx.begin() + d.idx_topk, idx.end(), [&](int32_t a, int32_t b) {
            if (sc[a] != sc[b]) return sc[a] > sc[b];
            return a < b;
          });
          std::memcpy(h_topk_idx_.data() + size_t(r) * d.idx_topk, idx.data(), size_t(d.idx_topk) * sizeof(int32_t));
        };
        if (nb == 1) {
          select_row(0);
        } else {
          std::atomic<uint32_t> next_r{0};
          auto job = [&](unsigned) {
            for (uint32_t r; (r = next_r.fetch_add(1, std::memory_order_relaxed)) < nb;) select_row(r);
          };
          const auto wfn = [](void* p, unsigned t, unsigned) { (*static_cast<decltype(job)*>(p))(t); };
          cpu_pool_->run(wfn, &job);
        }
      }
      trace_copy(d_topk_idx_.ptr(), h_topk_idx_.data(), size_t(nb) * d.idx_topk * sizeof(int32_t), "copy_dsa_topk_h2d");
      attention(row0, nb, true);
    }

    // 4) wo [4096 -> 3072]
    linear(bw.dsa.wo, d_mixer_o_bf16_.ptr(), d_mixer_out_f32_.ptr(), rows, true, "dsa_wo");
  }
}

void Mistral5Engine::run_block(const loader::M5BlockWeights& bw, uint32_t pos, uint32_t rows) {
  const auto& d = model_.desc;
  const bool moe = bw.spec.ffn == model::M5FfnKind::Moe;
  const bool draft = &bw == &model_.draft;
  trace_block_ = draft ? 99 : int32_t(bw.spec.block_idx);
  char blk_args[64];
  if (common::chrome_trace::enabled()) {
    std::snprintf(blk_args, sizeof(blk_args), "\"block\":%d,\"rows\":%u,\"moe\":%d", trace_block_, rows, int(moe));
  }
  common::chrome_trace::ScopedSpan blk_span(
      common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "block",
      draft ? "draft_block" : (bw.spec.mixer == model::M5MixerKind::Gdp ? "block_gdp" : "block_dsa"),
      common::chrome_trace::enabled() ? blk_args : "");
  const auto& ff = draft ? bw.attn_conn : bw.ffn_conn;
  const auto& m = bw.moe;
  const size_t routes = size_t(rows) * d.top_k;
  const size_t elements = size_t(rows) * d.expert_latent;
  const size_t bytes = (2 * routes + elements) * sizeof(float);
  auto* ids = d_stepA_pack_.as<uint32_t>();
  auto* weights = d_stepA_pack_.as<float>() + routes;
  auto* latent = weights + routes;
  auto* host_ids = h_stepA_usm_.as<uint32_t>();
  auto* host_w = h_stepA_usm_.as<float>() + routes;
  auto* host_x = host_w + routes;
  const auto slot = draft ? d.moe_layers : bw.spec.moe_idx;
  auto* host_y = h_cpu_y_usm_.as<float>() + size_t(slot) * capacity_ * d.expert_latent;
  uint32_t gpu = 0, cpu = 0;

  const auto& read = draft ? bw.attn_conn.read_logit : m.shortcut_read_logit;
  auto shortcut = [&](bool up, uint64_t flow_in = 0) {
    auto& k = *k_shortcut_;
    const auto& lin = up ? m.up_proj : m.gate_i8;
    const bool bf16 = !up && !model_.plan.options.int8_gate;
    const uint32_t bits = bf16 ? 16 : lin.kind == model::M5DenseWeights::Int4 ? 4 : 8;
    k.arg_ptr(0, d_streams_.ptr());
    k.arg_ptr(1, read.ptr());
    k.arg_ptr(2, (up ? m.latent_norm_w : m.shortcut_norm_w).ptr());
    k.arg_ptr(3, (bf16 ? m.gate.weight : lin.weight).ptr());
    k.arg_ptr(4, bits == 8 ? lin.scales.ptr() : read.ptr());
    k.arg_ptr(5, d_gpu_y_f32_.ptr());
    k.arg_ptr(6, d_cpu_y_f32_.ptr());
    k.arg_ptr(7, d_ffn_out_f32_.ptr());
    k.arg_ptr(8, ff.write_logit.ptr());
    k.arg_ptr(9, ff.ret_logit.ptr());
    k.arg_ptr(10, d_h_shortcut_.ptr());
    k.arg_ptr(11, d_route_logits_.ptr());
    k.arg(12, d.norm_eps);
    k.arg(13, d.max_forget);
    k.arg(14, uint32_t(up));
    k.arg(15, uint32_t(cpu != 0));
    k.arg(16, bits);
    trace_launch(k, bf16 ? d.num_experts / 16 : lin.N / 64, rows, 1, "moe",
                 up ? "m5_shortcut_up" : "m5_shortcut_gate", rows, flow_in, 0);
  };

  auto emit_mixer_and_shared = [&] {
    read_norm(bw.attn_conn.read_logit, bw.attn_norm_w, d_h_attn_.ptr(), rows, "attn_read_norm");
    run_mixer(bw, pos, rows);
    wide_write(bw.attn_conn, d_mixer_out_f32_, false, rows, "attn_wide_write");
    if (bw.spec.ffn == model::M5FfnKind::None) return;

    read_norm(ff.read_logit, bw.ffn_norm_w, d_h_ffn_.ptr(), rows, "ffn_read_norm");
    const auto& w1 = moe ? m.shared_w1 : bw.dense.w1;
    const auto& w2 = moe ? m.shared_w2 : bw.dense.w2;
    linear(w1, d_h_ffn_.ptr(), d_ffn_h_f32_.ptr(), rows, true, moe ? "shared_w1" : "dense_w1");
    k_clamped_relu2_->arg_ptr(0, d_ffn_h_f32_.ptr());
    k_clamped_relu2_->arg_ptr(1, d_ffn_h_bf16_.ptr());
    k_clamped_relu2_->arg(2, rows * w1.N);
    k_clamped_relu2_->arg(3, d.clamp_scale);
    trace_launch(*k_clamped_relu2_, cdiv(rows * w1.N, 256), 1, 1, "wide_res", "m5_clamped_relu2", rows);
    linear(w2, d_ffn_h_bf16_.ptr(), d_ffn_out_f32_.ptr(), rows, true, moe ? "shared_w2" : "dense_w2");
  };

  auto emit_vram_experts = [&](bool force_zero) {
    if (!force_zero) {
      k_f32_to_bf16_->arg_ptr(0, latent);
      k_f32_to_bf16_->arg_ptr(1, d_latent_bf16_.ptr());
      k_f32_to_bf16_->arg(2, uint32_t(elements));
      trace_launch(*k_f32_to_bf16_, cdiv(elements, 256), 1, 1, "moe_vram", "m5_f32_to_bf16", rows);

      // Alias y_part [rows * 10 * 768 f32] and union batch metadata inside d_qkvg_f32_, which is
      // dead after run_mixer() finishes (18,432 f32/row > 7,680 f32/row + metadata).
      auto* scratch_bytes = d_qkvg_f32_.as<uint8_t>();
      const size_t max_batches = size_t(rows) * d.top_k;
      const size_t y_part_bytes = max_batches * d.expert_latent * sizeof(float);
      const size_t meta_off = (y_part_bytes + 255u) & ~size_t(255u);
      auto* d_nb = reinterpret_cast<uint32_t*>(scratch_bytes + meta_off);
      auto* d_bvslot = d_nb + 64;
      auto* d_bcnt = d_bvslot + ((max_batches + 63u) & ~size_t(63u));
      auto* d_brs = d_bcnt + ((max_batches + 63u) & ~size_t(63u));

      k_vram_union_->arg_ptr(0, ids);
      k_vram_union_->arg_ptr(1, m.vram_slot_map.ptr());
      k_vram_union_->arg(2, rows);
      k_vram_union_->arg_ptr(3, d_nb);
      k_vram_union_->arg_ptr(4, d_bvslot);
      k_vram_union_->arg_ptr(5, d_bcnt);
      k_vram_union_->arg_ptr(6, d_brs);
      trace_launch(*k_vram_union_, 1, 1, 1, "moe_vram", "m5_vram_union", rows);

      k_exp_w1_->arg_ptr(0, d_latent_bf16_.ptr());
      k_exp_w1_->arg_ptr(1, d_nb);
      k_exp_w1_->arg_ptr(2, d_bvslot);
      k_exp_w1_->arg_ptr(3, d_bcnt);
      k_exp_w1_->arg_ptr(4, d_brs);
      k_exp_w1_->arg_ptr(5, m.vram_pool.ptr());
      k_exp_w1_->arg_ptr(6, d_exp_h_bf16_.ptr());
      k_exp_w1_->arg(7, d.clamp_scale);
      trace_launch(*k_exp_w1_, d.expert_inter / 64, uint32_t(max_batches), 1, "moe_vram", "m5_mxfp4_expert_w1", rows);

      k_exp_w2_->arg_ptr(0, d_exp_h_bf16_.ptr());
      k_exp_w2_->arg_ptr(1, d_nb);
      k_exp_w2_->arg_ptr(2, d_bvslot);
      k_exp_w2_->arg_ptr(3, d_bcnt);
      k_exp_w2_->arg_ptr(4, d_brs);
      k_exp_w2_->arg_ptr(5, m.vram_pool.ptr());
      k_exp_w2_->arg_ptr(6, scratch_bytes);
      trace_launch(*k_exp_w2_, d.expert_latent / 16, uint32_t(max_batches), 1, "moe_vram", "m5_mxfp4_expert_w2", rows);

      k_exp_w2_combine_->arg_ptr(0, scratch_bytes);
      k_exp_w2_combine_->arg_ptr(1, ids);
      k_exp_w2_combine_->arg_ptr(2, weights);
      k_exp_w2_combine_->arg_ptr(3, m.vram_slot_map.ptr());
      k_exp_w2_combine_->arg_ptr(4, d_gpu_y_f32_.ptr());
      trace_launch(*k_exp_w2_combine_, d.expert_latent / 64, rows, 1, "moe_vram", "m5_mxfp4_expert_w2_combine", rows);
    } else {
      trace_fill(d_gpu_y_f32_.ptr(), 0, elements * sizeof(float), "zero_gpu_y");
    }
  };

  // True zero-bubble overlap: when the mixer needs no host sync (all GDP blocks and dense DSA
  // blocks), submit mixer + shared FFN + VRAM experts to the GPU BEFORE waiting on Step A's
  // host stamp. The GPU runs them immediately behind fill(flag) with zero idle bubble while
  // the CPU wakes up and immediately launches io_uring + AVX-512 host experts.
  const uint32_t dsa_skip = (bw.spec.mixer == model::M5MixerKind::Dsa && bw.spec.dsa_idx == d.dsa_layers) ? 1u : 0u;
  const bool mixer_no_sync =
      bw.spec.mixer == model::M5MixerKind::Gdp || (pos + rows - dsa_skip) <= d.idx_topk;
  const bool presubmit = moe && mixer_no_sync;

  uint64_t stepA_flow = 0;
  if (moe) {
    // The shortcut sees the residual before attention, also in the draft block.
    if (!dpas_) shortcut(false);
    else {
      read_norm(read, m.shortcut_norm_w, d_h_shortcut_.ptr(), rows, "m5_shortcut_read_norm");
      if (model_.plan.options.int8_gate)
        linear(m.gate_i8, d_h_shortcut_.ptr(), d_route_logits_.ptr(), rows, true, "moe_gate_i8");
      else bf16_linear(m.gate, d_h_shortcut_.ptr(), d_route_logits_.ptr(), rows, "moe_gate_bf16");
    }
    k_route_->arg_ptr(0, d_route_logits_.ptr());
    k_route_->arg_ptr(1, m.router_biases.ptr());
    k_route_->arg_ptr(2, ids);
    k_route_->arg_ptr(3, weights);
    k_route_->arg(4, d.routed_scale);
    k_route_->arg(5, uint32_t(d.router_bias_score_space));
    trace_launch(*k_route_, 1, rows, 1, "moe", "m5_route", rows);
    linear(m.down_proj, d_h_shortcut_.ptr(), latent, rows, true, "moe_down_proj");

    // In-order submission makes the host-visible stamp follow the entire pack.
    auto* flag = h_stepA_usm_.as<uint32_t>() + h_stepA_usm_.size() / 4 - 1;
    std::atomic_ref<uint32_t> done(*flag);
    done.store(0, std::memory_order_relaxed);
    stepA_flow = common::chrome_trace::enabled() ? common::chrome_trace::next_flow_id() : 0;
    trace_copy(host_ids, ids, bytes, "copy_stepA_d2h");
    trace_fill(flag, 1, sizeof(uint32_t), "fill_stepA_flag", stepA_flow);

    if (presubmit) {
      emit_mixer_and_shared();
      emit_vram_experts(draft);
    }

    const auto t0 = std::chrono::steady_clock::now();
    {
      common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "sync",
                                          "stepA_spin_wait");
      // Spin up to 400 us, then yield up to 200 ms before falling back to host_synchronize() so a
      // presubmitted mixer/VRAM tail is never inadvertently drained before CPU experts start.
      const uint64_t yield_ns = presubmit ? 200'000'000ULL : 2'000'000ULL;
      const uint64_t timeout_ns = presubmit ? 500'000'000ULL : 20'000'000ULL;
      const bool ready_flag = l0::spin_then_block_batched(
          false, timeout_ns, 400'000ULL, yield_ns,
          [&] { return done.load(std::memory_order_acquire) != 0; },
          [&](uint64_t) {
            imm_.host_synchronize();
            return true;
          });
      if (!ready_flag) imm_.host_synchronize();
    }
    acc_stepA_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    for (uint32_t r = 0; r < rows; ++r) {
      auto& row = cpu_rows_[r];
      row = {host_x + r * d.expert_latent, host_y + r * d.expert_latent, 0, {}, {}};
      for (uint32_t k = r * d.top_k; k < (r + 1) * d.top_k; ++k) {
        const auto id = host_ids[k];
        if (!draft) ++route_counts_[size_t(slot) * d.num_experts + id];
        if (m.host_vram_slot_map[id] >= 0) ++gpu;
        else {
          row.index[row.count] = id;
          row.weight[row.count++] = host_w[k];
          ++cpu;
        }
      }
    }
    vram_hits_ += gpu;
    host_evals_ += cpu;
  }

  if (!presubmit) {
    emit_mixer_and_shared();
    if (bw.spec.ffn == model::M5FfnKind::None) return;
    if (!moe) {
      wide_write(ff, d_ffn_out_f32_, false, rows, "dense_wide_write");
      return;
    }
    emit_vram_experts(gpu == 0);
  }

  uint64_t cpu_done_flow = 0;
  if (cpu) {
    if (stepA_flow) {
      common::chrome_trace::flow_end(stepA_flow, common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain,
                                     "handoff", "stepA_to_cpu", common::chrome_trace::now_us());
    }
    char eval_args[96];
    if (common::chrome_trace::enabled()) {
      std::snprintf(eval_args, sizeof(eval_args), "\"block\":%d,\"cpu_slots\":%u,\"gpu_slots\":%u,\"rows\":%u",
                    trace_block_, cpu, gpu, rows);
    }
    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "cpu_moe",
                                        "host_experts_eval", common::chrome_trace::enabled() ? eval_args : "");
    const auto t0 = std::chrono::steady_clock::now();
    if (!cpu::mxfp4_bf16(cpu_isa_)) {
      for (size_t j = 0; j < elements; ++j)
        host_x[j] = common::bf16_to_f32(common::f32_to_bf16(host_x[j]));
    }
    auto& store = draft ? model_.draft_experts : model_.host_experts;
    const double overlap = store.evaluate(bw.spec.moe_idx, {cpu_rows_.data(), rows}, d.clamp_scale,
                                          h_cpu_scratch_, *cpu_pool_);
    acc_fetch_ms_ += overlap;
    acc_cpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() - overlap;
    cpu_done_flow = common::chrome_trace::enabled() ? common::chrome_trace::next_flow_id() : 0;
    if (cpu_done_flow) {
      common::chrome_trace::flow_start(cpu_done_flow, common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain,
                                       "handoff", "cpu_to_gpu", common::chrome_trace::now_us());
    }
    trace_copy(d_cpu_y_f32_.ptr(), host_y, elements * sizeof(float), "copy_cpu_y_h2d", cpu_done_flow, 0);
  }

  if (!dpas_) {
    shortcut(true, 0);
    return;
  }
  k_rmsnorm_add_->arg_ptr(0, d_gpu_y_f32_.ptr());
  k_rmsnorm_add_->arg_ptr(1, d_cpu_y_f32_.ptr());
  k_rmsnorm_add_->arg(2, uint32_t(cpu != 0));
  k_rmsnorm_add_->arg_ptr(3, m.latent_norm_w.ptr());
  k_rmsnorm_add_->arg_ptr(4, d_routed_norm_bf16_.ptr());
  k_rmsnorm_add_->arg(5, d.expert_latent);
  k_rmsnorm_add_->arg(6, d.norm_eps);
  trace_launch(*k_rmsnorm_add_, 1, rows, 1, "moe", "m5_rmsnorm_f32_add", rows);
  linear(m.up_proj, d_routed_norm_bf16_.ptr(), d_routed_out_f32_.ptr(), rows, true, "moe_up_proj");
  wide_write(ff, d_routed_out_f32_, true, rows, "moe_wide_write");
}

void Mistral5Engine::project_draft(const uint16_t* embedding, const uint16_t* hidden, uint32_t rows) {
  const auto& d = model_.desc;
  k_mtp_input_->arg_ptr(0, embedding);
  k_mtp_input_->arg_ptr(1, hidden);
  k_mtp_input_->arg_ptr(2, model_.mtp_norm_e.ptr());
  k_mtp_input_->arg_ptr(3, model_.mtp_norm_h.ptr());
  k_mtp_input_->arg_ptr(4, d_mtp_input_.ptr());
  k_mtp_input_->arg(5, d.dim);
  k_mtp_input_->arg(6, d.norm_eps);
  trace_launch(*k_mtp_input_, 2, rows, 1, "wide_res", "m5_mtp_input", rows);
  linear(model_.mtp_linear, d_mtp_input_.ptr(), d_mtp_proj_.ptr(), rows, true, "mtp_linear");
  k_f32_to_bf16_->arg_ptr(0, d_mtp_proj_.ptr());
  k_f32_to_bf16_->arg_ptr(1, d_mtp_hidden_.ptr());
  k_f32_to_bf16_->arg(2, rows * d.dim);
  trace_launch(*k_f32_to_bf16_, cdiv(rows * d.dim, 256), 1, 1, "wide_res", "m5_f32_to_bf16", rows);
  k_wide_init_->arg_ptr(0, d_mtp_hidden_.ptr());
  k_wide_init_->arg_ptr(1, d_streams_.ptr());
  k_wide_init_->arg(2, d.dim);
  trace_launch(*k_wide_init_, cdiv(d.dim, 256), rows, 1, "wide_res", "m5_wide_init", rows);
}

double Mistral5Engine::logits(const void* hidden, uint32_t rows, bool check_draft, bool is_draft,
                              bool prefetch_sample) {
  trace_block_ = -1;
  prefetched_row_ = -1;
  draft_cands_valid_ = false;
  const bool draft_q2 = is_draft && rows == 1 && !model_.plan.options.funnel_head && model_.draft_head.q2_weight.ptr();
  common::chrome_trace::ScopedSpan log_sp(
      common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "lm_head",
      model_.plan.options.funnel_head ? "logits_funnel" : (draft_q2 ? "logits_draft_q2" : "logits_full"));
  const auto t0 = std::chrono::steady_clock::now();
  if (draft_q2) {
    constexpr uint32_t kPerBucket = 2;
    constexpr uint32_t kRescoreCands = 256 * kPerBucket;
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
    trace_launch(*k_funnel_topk_, 256, 1, 1, "lm_head", "m5_funnel_topk", 1);

    k_rescore_i8_->arg_ptr(0, model_.lm_head.weight.ptr());
    k_rescore_i8_->arg_ptr(1, model_.lm_head.scales.ptr());
    k_rescore_i8_->arg_ptr(2, hidden);
    k_rescore_i8_->arg_ptr(3, d_funnel_ids_.ptr());
    k_rescore_i8_->arg_ptr(4, d_funnel_vals_.ptr());
    k_rescore_i8_->arg_ptr(5, d_logits_f32_.ptr());
    k_rescore_i8_->arg(6, model_.lm_head.K);
    k_rescore_i8_->arg(7, model_.lm_head.N);
    k_rescore_i8_->arg(8, kPerBucket);
    trace_launch(*k_rescore_i8_, kRescoreCands, 1, 1, "lm_head", "m5_lm_head_rescore_i8", 1);

    k_draft_select_->arg_ptr(0, d_funnel_ids_.ptr());
    k_draft_select_->arg_ptr(1, d_funnel_vals_.ptr());
    k_draft_select_->arg_ptr(2, d_arg_out_.ptr());
    k_draft_select_->arg_ptr(3, d_arg_vals_.ptr());
    k_draft_select_->arg(4, kRescoreCands);
    k_draft_select_->arg(5, kPerBucket);
    k_draft_select_->arg(6, vocab());
    trace_launch(*k_draft_select_, 1, 1, 1, "lm_head", "m5_draft_select", 1);

    trace_copy(h_next_id_usm_.ptr(), d_arg_out_.ptr(), sizeof(uint32_t), "copy_argmax_d2h");
    if (check_draft)
      trace_copy(h_stepA_usm_.ptr(), d_arg_vals_.ptr(), sizeof(float), "copy_draft_scores_d2h");
    if (prefetch_sample) {
      trace_copy(h_funnel_ids_usm_.ptr(), d_funnel_ids_.ptr(), 1024 * sizeof(uint32_t), "copy_draft_cands_d2h");
      trace_copy(h_funnel_vals_usm_.ptr(), d_funnel_vals_.ptr(), kRescoreCands * sizeof(float), "copy_draft_cands_d2h");
    }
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
    constexpr uint32_t kStage1Top = 1024;
    constexpr uint32_t kRescoreTop = 512;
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
    trace_launch(*k_funnel_topk_, 256, rows, 1, "lm_head", "m5_funnel_topk", rows);

    trace_copy(h_funnel_x_usm_.ptr(), hidden, size_t(rows) * fh.K * sizeof(uint16_t), "copy_funnel_x");
    trace_copy(h_funnel_ids_usm_.ptr(), d_funnel_ids_.ptr(), size_t(rows) * kStage1Top * sizeof(uint32_t),
               "copy_funnel_ids");
    trace_copy(h_funnel_vals_usm_.ptr(), d_funnel_vals_.ptr(), size_t(rows) * kStage1Top * sizeof(float),
               "copy_funnel_vals");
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
  // The draft block has consumed its host routing pack. Reuse it for the
  // single row's 1 KiB of winners before the existing argmax wait.
  if (check_draft)
    trace_copy(h_stepA_usm_.ptr(), d_arg_vals_.ptr(), kArgmaxGroups * sizeof(float), "copy_draft_scores_d2h");
  if (prefetch_sample)
    trace_copy(h_logits_usm_[0].ptr(), d_logits_f32_.ptr(), size_t(vocab()) * sizeof(float), "copy_logits_d2h");
  {
    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "sync",
                                        "tail_lm_head_sync");
    imm_.host_synchronize();
  }
  trace_drain();
  if (prefetch_sample) {
    prefetched_row_ = 0;
    prefetched_slot_ = 0;
  }
  acc_tail_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return check_draft ? draft_share({h_stepA_usm_.as<float>(), kArgmaxGroups}) : 0;
}

void Mistral5Engine::forward(std::span<const uint32_t> ids, bool prompt, bool head, bool prefetch_sample) {
  if (ids.size() > max_len_ - pos_) throw std::runtime_error("Mistral5Engine: sequence exceeded max_len");
  const auto& d = model_.desc;
  const uint32_t rows = ids.size();
  trace_block_ = -1;
  char fargs[64];
  if (common::chrome_trace::enabled()) {
    std::snprintf(fargs, sizeof(fargs), "\"pos\":%u,\"rows\":%u,\"prompt\":%d", pos_, rows, int(prompt));
  }
  common::chrome_trace::ScopedSpan fsp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "step",
                                       prompt ? "forward_prompt" : (rows > 1 ? "forward_verify" : "forward_step"),
                                       common::chrome_trace::enabled() ? fargs : "");
  {
    common::chrome_trace::ScopedSpan esp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "io",
                                         "embed_read_rows");
    for (uint32_t i = 0; i < rows; ++i)
      model_.embed.read_row(ids[i], h_embed_usm_.as<uint16_t>() + i * d.dim);
  }
  trace_copy(d_embed_.ptr(), h_embed_usm_.ptr(), rows * d.dim * 2, "copy_embed_h2d");
  k_wide_init_->arg_ptr(0, d_embed_.ptr());
  k_wide_init_->arg_ptr(1, d_streams_.ptr());
  k_wide_init_->arg(2, d.dim);
  trace_launch(*k_wide_init_, cdiv(d.dim, 256), rows, 1, "wide_res", "m5_wide_init", rows);

  dpas_ = prompt && model_.plan.options.dpas;
  verifying_ = !prompt && rows > 1;
  verify_gdp_slot_ = gdp_slot_;
  for (const auto& bw : model_.blocks) run_block(bw, pos_, rows);
  if (verifying_) gdp_slot_ = (verify_gdp_slot_ + rows) % gdp_slots_;
  dpas_ = false;
  trace_block_ = -1;
  auto* h = d_hidden_.as<uint16_t>();
  if (head || max_drafts()) read_norm(model_.final_read_logit, model_.final_norm_w, h + d.dim, rows, "final_read_norm");
  if (max_drafts()) {
    // Rewrite the speculative keys with target hidden rows. Only the next
    // pair depends on the preceding chunk, whose hidden row lives at h[0].
    const uint32_t skip = pos_ == 0;
    if (rows > skip) {
      trace_block_ = 99;
      project_draft(d_embed_.as<uint16_t>() + skip * d.dim, h + skip * d.dim, rows - skip);
      const auto& draft = model_.draft;
      read_norm(draft.attn_conn.read_logit, draft.attn_norm_w, d_h_attn_.ptr(), rows - skip, "draft_kv_read_norm");
      run_mixer(draft, pos_ + skip, rows - skip, true);
      trace_block_ = -1;
    }
    trace_copy(h, h + rows * d.dim, d.dim * 2, "copy_last_hidden");
  }
  if (head) {
    logits(h + (verifying_ ? 1 : rows) * d.dim, verifying_ ? rows : 1, false, false, prefetch_sample);
    logit_row_ = verifying_ ? rows - 1 : 0;
    pending_ = h_next_id_usm_.as<uint32_t>()[logit_row_];
  } else {
    imm_.host_synchronize();
    trace_drain();
  }
  pos_ += rows;
  steps_ += rows;
}

uint32_t Mistral5Engine::step(uint32_t token_id) {
  forward({&token_id, 1}, false, true);
  return pending_;
}

uint32_t Mistral5Engine::ingest(const std::vector<uint32_t>& ids, const BlockHook& hook) {
  if (ids.empty()) throw std::invalid_argument("Mistral5Engine::ingest: empty prompt");
  if (ids.size() > max_len_ - pos_) throw std::runtime_error("Mistral5Engine: sequence exceeded max_len");
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "step",
                                      "m5_ingest");
  uint32_t cap = model_.plan.options.chunk;
  if (model_.desc.moe_layers)
    cap = std::min(cap, model_.host_experts.ram_capacity() / model_.desc.top_k);
  for (size_t i = 0; i < ids.size();) {
    const auto n = std::min<size_t>({cap, kBlock - pos_ % kBlock, ids.size() - i});
    forward({ids.data() + i, n}, true, i + n == ids.size());
    i += n;
    if (hook && (pos_ % kBlock == 0 || i == ids.size())) hook(pos_, pos_ % kBlock == 0);
  }
  return pending_;
}

std::vector<uint32_t> Mistral5Engine::step_many(uint32_t k, uint32_t anchor, const Sample& sample, bool fixed_k) {
  if (pos_ == max_len_) throw std::runtime_error("Mistral5Engine: sequence exceeded max_len");
  common::chrome_trace::ScopedSpan sm_sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "step",
                                         "m5_step_many");
  const double step_t0 = common::chrome_trace::enabled() ? common::chrome_trace::now_us() : 0.0;
  const uint64_t nvme0 = model_.host_experts.nvme_misses();
  const uint64_t vram0 = vram_hits_, host0 = host_evals_;
  const uint32_t limit = std::min({k, max_drafts(), max_len_ - pos_ - 1});
  std::vector<uint32_t> ids{anchor};
  const auto& d = model_.desc;
  const auto& draft = model_.draft;
  for (uint32_t i = 0; i < limit; ++i) {
    common::chrome_trace::ScopedSpan dsp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "draft",
                                         "mtp_draft_step");
    trace_block_ = 99;
    model_.embed.read_row(ids.back(), h_embed_usm_.as<uint16_t>());
    trace_copy(d_embed_.ptr(), h_embed_usm_.ptr(), d.dim * 2, "copy_draft_embed");
    project_draft(d_embed_.as<uint16_t>(), (i ? d_mtp_hidden_ : d_hidden_).as<uint16_t>(), 1);
    run_block(draft, pos_ + i, 1);
    read_norm(draft.attn_conn.read_logit, model_.mtp_norm, d_mtp_hidden_.ptr(), 1, "mtp_final_norm");
    const double share = logits(d_mtp_hidden_.ptr(), 1, !fixed_k, true, bool(sample));
    // One more target row cost about a third of a token on the B580.
    // Below that share only 6 of 31 guesses matched the target.
    if (!fixed_k && share < 1.0 / 3) break;
    logit_row_ = 0;
    ids.push_back(sample ? sample(ids) : *h_next_id_usm_.as<uint32_t>());
    // Below 0.8 only 19 of 146 subsequent drafts survived.
    if (!fixed_k && share < 0.8) break;
  }
  last_drafts_ = uint32_t(ids.size()) - 1;
  verify_start_ = pos_;
  forward(ids, false, true, bool(sample));
  uint32_t keep = 1;
  auto* predictions = h_next_id_usm_.as<uint32_t>();
  bool inflight_next = false;
  for (;; ++keep) {
    logit_row_ = keep - 1;
    if (sample) {
      if (!model_.plan.options.funnel_head && keep < ids.size()) {
        const uint32_t next_slot = keep & 1u;
        trace_copy(h_logits_usm_[next_slot].ptr(),
                   d_logits_f32_.as<float>() + size_t(keep) * vocab(),
                   size_t(vocab()) * sizeof(float), "copy_logits_d2h");
        inflight_next = true;
      }
      predictions[logit_row_] = sample({ids.data(), keep});
    }
    pending_ = predictions[logit_row_];
    const bool stop = (keep == ids.size() || ids[keep] != pending_);
    if (inflight_next) {
      imm_.host_synchronize();
      trace_drain();
      inflight_next = false;
      if (!stop) {
        prefetched_row_ = int32_t(keep);
        prefetched_slot_ = keep & 1u;
      }
    }
    if (stop) break;
  }
  drafted_ += last_drafts_;
  accepted_ += keep - 1;
  truncate_to(verify_start_ + keep);
  if (common::chrome_trace::enabled()) {
    const double t1 = common::chrome_trace::now_us();
    const double dt_s = (t1 - step_t0) * 1e-6;
    if (dt_s > 0.0) {
      common::chrome_trace::counter(common::chrome_trace::kPidCpu, "Instant tok/s", t1, "tok_s",
                                    double(keep) / dt_s);
    }
    const uint64_t dv = vram_hits_ - vram0, dh = host_evals_ - host0;
    if (dv + dh > 0) {
      common::chrome_trace::counter(common::chrome_trace::kPidGpu, "VRAM Hit %", t1, "pct",
                                    100.0 * double(dv) / double(dv + dh));
    }
    common::chrome_trace::counter(common::chrome_trace::kPidIo, "NVMe Misses/burst", t1, "misses",
                                  double(model_.host_experts.nvme_misses() - nvme0));
    common::chrome_trace::counter(common::chrome_trace::kPidCpu, "MTP Accepted", t1, "accepted",
                                  double(keep - 1));
  }
  ids.resize(keep);
  return ids;
}

void Mistral5Engine::truncate_to(uint32_t pos) {
  if (pos == pos_) return;
  if (!verifying_ || pos <= verify_start_ || pos > pos_)
    throw std::logic_error("Mistral 5 cannot rewind beyond the verified rows");
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "sync",
                                      "truncate_to_rewind");
  const uint32_t keep = pos - verify_start_;
  // O(1) GDP state ring rewind: zero device copies and zero host_synchronize().
  gdp_slot_ = (verify_gdp_slot_ + keep) % gdp_slots_;
  const auto dim = model_.desc.dim;
  trace_copy(d_hidden_.ptr(), d_hidden_.as<uint16_t>() + keep * dim, dim * 2, "rewind_hidden");
  logit_row_ = keep - 1;
  pending_ = h_next_id_usm_.as<uint32_t>()[logit_row_];
  steps_ -= pos_ - pos;
  pos_ = pos;
}

size_t Mistral5Engine::state_bytes() const {
  return model_.desc.gdp_layers * (conv_bytes_ + rec_bytes_) + (max_drafts() ? 2 * model_.desc.dim : 0);
}

size_t Mistral5Engine::kv_bytes(uint32_t rows) const {
  return dsa_kv_cache_.size() * rows * (4 * model_.desc.dsa_kv_dim() + 2 * model_.desc.idx_dim);
}

void Mistral5Engine::transfer_state(void* host, bool load) {
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "prefix",
                                      load ? "load_state" : "save_state");
  auto* p = static_cast<uint8_t*>(host);
  const uint32_t slot = load ? 0u : gdp_slot_;
  auto copy = [&](const l0::Mem& m, size_t n) {
    uint8_t* dev = m.as<uint8_t>() + size_t(slot) * n;
    if (load) trace_copy(dev, p, n, "copy_state_h2d");
    else trace_copy(p, dev, n, "copy_state_d2h");
    p += n;
  };
  for (auto& m : gdp_conv_state_) copy(m, conv_bytes_);
  for (auto& m : gdp_rec_state_) copy(m, rec_bytes_);
  if (max_drafts()) {
    if (load) trace_copy(d_hidden_.ptr(), p, 2 * model_.desc.dim, "copy_hidden_h2d");
    else trace_copy(p, d_hidden_.ptr(), 2 * model_.desc.dim, "copy_hidden_d2h");
  }
  imm_.host_synchronize();
  trace_drain();
  if (load) {
    gdp_slot_ = 0;
    verify_gdp_slot_ = 0;
  }
}

void Mistral5Engine::transfer_kv(uint32_t begin, uint32_t end, void* host, bool load) {
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "prefix",
                                      load ? "load_kv" : "save_kv");
  auto* p = static_cast<uint8_t*>(host);
  auto copy = [&](const l0::Mem& m, size_t stride) {
    auto* dev = m.as<uint8_t>() + begin * stride;
    const auto n = (end - begin) * stride;
    if (load) trace_copy(dev, p, n, "copy_kv_h2d");
    else trace_copy(p, dev, n, "copy_kv_d2h");
    p += n;
  };
  for (auto& m : dsa_kv_cache_) copy(m, 4 * model_.desc.dsa_kv_dim());
  for (auto& m : dsa_idx_k_cache_) copy(m, 2 * model_.desc.idx_dim);
  imm_.host_synchronize();
  trace_drain();
}

void Mistral5Engine::save_state(void* host) { transfer_state(host, false); }

void Mistral5Engine::load_state(const void* host, uint32_t pos) {
  transfer_state(const_cast<void*>(host), true);
  pos_ = pos;
  verifying_ = false;
}

void Mistral5Engine::save_kv(uint32_t begin, uint32_t end, void* host) {
  transfer_kv(begin, end, host, false);
}

void Mistral5Engine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  transfer_kv(begin, end, const_cast<void*>(host), true);
}

void Mistral5Engine::save_head(void* host) {
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "prefix",
                                      "save_head");
  read_logits_into(static_cast<float*>(host));
  std::memcpy(static_cast<float*>(host) + vocab(), &pending_, sizeof(pending_));
}

void Mistral5Engine::load_head(const void* host) {
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "prefix",
                                      "load_head");
  std::memcpy(h_logits_usm_[0].ptr(), host, size_t(vocab()) * sizeof(float));
  trace_copy(d_logits_f32_.ptr(), h_logits_usm_[0].ptr(), size_t(vocab()) * sizeof(float), "copy_logits_h2d");
  imm_.host_synchronize();
  trace_drain();
  logit_row_ = 0;
  prefetched_row_ = 0;
  prefetched_slot_ = 0;
  draft_cands_valid_ = false;
  funnel_scores_valid_ = false;
  std::memcpy(&pending_, static_cast<const float*>(host) + vocab(), sizeof(pending_));
}

std::vector<uint32_t> Mistral5Engine::generate(uint32_t n, const std::function<void(uint32_t)>& on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  const auto t0 = std::chrono::steady_clock::now();
  while (out.size() + 1 < n) {
    for (auto id : step_many(n - out.size() - 2)) {
      out.push_back(id);
      if (on_token) on_token(id);
    }
  }
  if (n) {
    out.push_back(pending_);
    if (on_token) on_token(pending_);
  }
  last_gen_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  last_tok_per_s_ = (n > 1 && last_gen_ms_ > 0.0) ? double(n - 1) * 1000.0 / last_gen_ms_ : 0.0;
  return out;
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
    constexpr uint32_t kRescoreTop = 512;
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
  constexpr uint32_t kPerBucket = 2;
  const uint32_t* raw_ids = h_funnel_ids_usm_.as<uint32_t>();
  const float* raw_vals = h_funnel_vals_usm_.as<float>();
  uint32_t n = 0;
  for (uint32_t ci = 0; ci < kDraftRescoreCands; ++ci) {
    const uint32_t bucket = ci / kPerBucket;
    const uint32_t slot = ci - bucket * kPerBucket;
    const uint32_t id = raw_ids[bucket * 4u + slot];
    if (id < vocab()) {
      ids[n] = id;
      vals[n] = raw_vals[ci];
      ++n;
    }
  }
  return n;
}

M5Stats Mistral5Engine::stats() const {
  M5Stats s;
  s.vram_expert_hits = vram_hits_;
  s.host_expert_evals = host_evals_;
  s.ram_hits = model_.host_experts.ram_hits();
  s.nvme_misses = model_.host_experts.nvme_misses();
  s.steps = steps_;
  s.drafted = drafted_;
  s.accepted = accepted_;
  s.total_gen_ms = last_gen_ms_;
  s.tok_per_s = last_tok_per_s_;
  if (steps_ > 0) {
    s.stepA_sync_ms = acc_stepA_ms_ / double(steps_);
    s.cpu_fetch_ms = acc_fetch_ms_ / double(steps_);
    s.cpu_compute_ms = acc_cpu_ms_ / double(steps_);
    s.tail_sync_ms = acc_tail_ms_ / double(steps_);
  }
  return s;
}

void Mistral5Engine::reset_stats() {
  vram_hits_ = host_evals_ = steps_ = drafted_ = accepted_ = 0;
  model_.host_experts.reset_stats();
  acc_stepA_ms_ = acc_fetch_ms_ = acc_cpu_ms_ = acc_tail_ms_ = 0.0;
}

void Mistral5Engine::load_profile_counts(const std::string& path) {
  std::ifstream pf(path, std::ios::binary);
  if (!pf) return;
  std::vector<uint32_t> prev(route_counts_.size(), 0);
  pf.read(reinterpret_cast<char*>(prev.data()), std::streamsize(prev.size() * sizeof(uint32_t)));
  if (!pf) return;
  for (size_t i = 0; i < route_counts_.size(); ++i) route_counts_[i] += prev[i];
}

void Mistral5Engine::save_profile(const std::string& path) const {
  std::ofstream pf(path, std::ios::binary);
  if (!pf) throw std::runtime_error("cannot write profile: " + path);
  pf.write(reinterpret_cast<const char*>(route_counts_.data()),
           std::streamsize(route_counts_.size() * sizeof(uint32_t)));
}

}  // namespace runtime::mistral5
