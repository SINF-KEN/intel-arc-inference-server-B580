#include "runtime/mistral5/mistral5_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "common/bf16.h"
#include "common/chrome_trace.h"
#include "cpu/cpu_pick.h"
#include "kernels/kernels.h"
#include "l0/spin_wait.h"

namespace runtime::mistral5 {
namespace {

inline uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

l0::Mem dev_alloc(l0::Context& ctx, size_t bytes) {
  return l0::Mem(ctx, l0::MemKind::Device, std::max<size_t>(bytes, 256), 256);
}

}  // namespace

Mistral5Engine::Mistral5Engine(l0::Context& ctx, loader::Mistral5LoadedModel model, uint32_t max_len)
    : ctx_(ctx),
      model_(std::move(model)),
      max_len_(max_len),
      imm_(l0::CmdList::immediate_async(ctx)),
      copy_cl_(l0::CmdList::immediate_copy(ctx)) {
  if (model_.desc.dim > 4096)
    throw std::invalid_argument("Mistral 5 hidden dim exceeds wide-residual kernel SLM limit (4096)");
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const auto& opt = model_.plan.options;
  if (opt.cpu_threads > hw) throw std::invalid_argument("Mistral 5 CPU thread count exceeds hardware threads");
  // Default to physical cores + 2 SMT threads (hides vpermw/vdpbf16ps latency and raises DDR5 bandwidth)
  // with lazy caller pinning so caller runs job 0 directly without altering server thread affinity at construction.
  const unsigned phys = std::max(1u, cpu::physical_cores());
  const unsigned threads = opt.cpu_threads ? opt.cpu_threads : std::min(hw, phys + 2u);
  cpu_pool_ = std::make_unique<cpu::Pool>(threads, cpu::pick_cpus(), false, true);
  cpu_isa_ = cpu::best_isa();
  if (common::chrome_trace::enabled()) {
    gpu_trace_ = std::make_unique<l0::GpuTraceRing>(ctx_, common::chrome_trace::kTidGpuCompute);
  }
  if (const char* env = std::getenv("B70_M5_PREFETCH"); env && env[0] == '0' && env[1] == '\0') {
    prefetch_enabled_ = false;
  }
  if (const char* env = std::getenv("B70_M5_BLOCK2_SHADOW"); env && env[0] == '0' && env[1] == '\0') {
    block2_shadow_enabled_ = false;
  }
  load_kernels();
  alloc_state();
  init_dynamic_vram();
  reset();
}

Mistral5Engine::~Mistral5Engine() {
  if (const char* env = std::getenv("B70_M5_PREFETCH_STATS"); env && env[0] == '1') {
    std::fprintf(stderr, "mistral5 prefetch: submitted=%llu hits=%llu ready_hits=%llu\n",
                 (unsigned long long)model_.host_experts.pf_submitted(),
                 (unsigned long long)model_.host_experts.pf_hits(),
                 (unsigned long long)model_.host_experts.pf_ready_hits());
  }
  model_.host_experts.drain_prefetch();
  poll_vram_promotions(-1, false, 0, true);
  if (dynamic_vram_ || gpu_trace_) {
    imm_.host_synchronize();
  }
  if (gpu_trace_) {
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
  k_wide_write_read_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_wide_write_read_norm"));
  k_wide_write_read_->group_size(256);
  k_gate_down_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_gate_down"));
  k_gate_down_->group_size(64);
  k_gate_down_->prefer_large_cache();
  k_up_wide_write_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_up_wide_write"));
  k_up_wide_write_->group_size(64);
  k_up_wide_write_->prefer_large_cache();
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
  k_exp_w1_->prefer_large_cache();
  k_exp_w2_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_mxfp4_expert_w2_union"));
  k_exp_w2_->group_size(64);
  k_exp_w2_->prefer_large_cache();
  k_exp_w2_combine_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_mxfp4_expert_w2_combine"));
  k_exp_w2_combine_->group_size(64);
  k_swizzle_expert_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_swizzle_expert_gpu"));
  k_swizzle_expert_->group_size(64);
  k_unswizzle_expert_ = std::make_unique<l0::Kernel>(mod_moe_->kernel("m5_unswizzle_expert_gpu"));
  k_unswizzle_expert_->group_size(64);

  k_linear_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_linear"));
  k_linear_->group_size(64);
  k_linear_->prefer_large_cache();
  k_dpas_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_dpas"));
  k_dpas_->group_size(64);
  k_dpas_->prefer_large_cache();
  k_mtp_input_ = std::make_unique<l0::Kernel>(mod_wide_->kernel("m5_mtp_input"));
  k_mtp_input_->group_size(256);
  k_gemv_bf16_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_gemv_bf16"));
  k_gemv_bf16_->group_size(64);
  k_gemv_bf16_ksplit_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_gemv_bf16_ksplit"));
  k_gemv_bf16_ksplit_->group_size(64);
  k_argmax_s1_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_argmax_s1"));
  k_argmax_s1_->group_size(256);
  k_argmax_s2_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_argmax_s2"));
  k_argmax_s2_->group_size(256);
  const bool funnel = model_.plan.options.funnel_head;
  if (funnel || model_.draft_head.q2_weight.ptr()) {
    k_funnel_topk_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_funnel_topk"));
    k_funnel_topk_->group_size(256);
    if (!funnel) {
      k_rescore_i8_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_lm_head_rescore_i8"));
      k_rescore_i8_->group_size(64);
      k_draft_select_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_draft_select"));
      k_draft_select_->group_size(256);
    }
    const uint32_t variants = funnel ? 4 : 1;
    for (uint32_t m = 0; m < variants; ++m) {
      mod_funnel_q2_[m] = std::make_unique<l0::Module>(ctx_, kernels::path("m5_funnel_q2_M" + std::to_string(m + 1)));
      k_funnel_q2_[m] = std::make_unique<l0::Kernel>(mod_funnel_q2_[m]->kernel("gemv_q2_funnel"));
      k_funnel_q2_[m]->group_size(64);
      k_funnel_q2_[m]->prefer_large_cache();
    }
  }
  if (!funnel && model_.desc.vocab == 262144) {
    mod_cand_ = std::make_unique<l0::Module>(ctx_, kernels::path("m5_candidate_262144_K64"));
    k_cand_s1_ = std::make_unique<l0::Kernel>(mod_cand_->kernel("df_candidate_select1"));
    k_cand_s1_->group_size(256);
    k_cand_s2_ = std::make_unique<l0::Kernel>(mod_cand_->kernel("df_candidate_select2_values"));
    k_cand_s2_->group_size(256);
    k_softmax_sum_ = std::make_unique<l0::Kernel>(mod_lin_->kernel("m5_softmax_sum"));
    k_softmax_sum_->group_size(256);
  }
}

void Mistral5Engine::alloc_state() {
  const auto& d = model_.desc;
  const uint32_t verify = max_drafts() + 1;
  gdp_slots_ = verify;
  capacity_ = std::max(verify, model_.plan.options.chunk);
  conv_bytes_ = size_t(d.gdp_conv_k - 1) * d.gdp_conv_dim() * 2;
  rec_bytes_ = size_t(d.gdp_v_heads) * d.gdp_k_dim * d.gdp_v_dim * sizeof(uint16_t);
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
  mk(d_ffn_h_bf16_, size_t(d.hidden_dim) * 2);
  mk(d_ffn_out_f32_, size_t(d.dim) * sizeof(float));
  mk(d_route_logits_, size_t(d.num_experts) * sizeof(float));
  const size_t stepA_bytes = size_t(d.top_k) * (sizeof(uint32_t) + sizeof(float)) +
                             size_t(d.expert_latent) * sizeof(float);
  mk(d_stepA_pack_, stepA_bytes);
  {
    const size_t max_b = size_t(capacity_) * d.top_k;
    const size_t stride_u32 = (max_b + 63u) & ~size_t(63u);
    const size_t meta_bytes = (64u + 6u * stride_u32 + 64u * stride_u32) * sizeof(uint32_t);
    l0::Mem um = dev_alloc(ctx_, meta_bytes);
    um.swap(d_vram_union_meta_);
  }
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
  const bool funnel = model_.plan.options.funnel_head;
  if (funnel || model_.draft_head.q2_weight.ptr()) {
    // The draft scout runs one row and returns only the rescored values.
    // Full funnel verification also reads the hidden rows for host rescoring.
    const size_t candidates = (funnel ? size_t(verify) : 1) * kStage1Top;
    const size_t values = funnel ? candidates : kDraftRescoreCands;
    l0::Mem fi = dev_alloc(ctx_, candidates * sizeof(uint32_t));
    fi.swap(d_funnel_ids_);
    l0::Mem fv = dev_alloc(ctx_, candidates * sizeof(float));
    fv.swap(d_funnel_vals_);
    if (funnel) {
      l0::Mem hfx(ctx_, l0::MemKind::Host, size_t(verify) * d.dim * sizeof(uint16_t), 64);
      h_funnel_x_usm_.swap(hfx);
    }
    l0::Mem hfi(ctx_, l0::MemKind::Host, candidates * sizeof(uint32_t), 64);
    h_funnel_ids_usm_.swap(hfi);
    l0::Mem hfv(ctx_, l0::MemKind::Host, values * sizeof(float), 64);
    h_funnel_vals_usm_.swap(hfv);
  }

  if (!funnel && d.vocab == 262144) {
    const uint32_t chunks = d.vocab / 4096u;
    l0::Mem cp = dev_alloc(ctx_, size_t(verify) * chunks * kTopLogits * 2u * sizeof(float));
    cp.swap(d_cand_part_);
    l0::Mem ci = dev_alloc(ctx_, size_t(verify) * kTopLogits * sizeof(uint32_t));
    ci.swap(d_cand_ids_);
    l0::Mem cv = dev_alloc(ctx_, size_t(verify) * kTopLogits * sizeof(float));
    cv.swap(d_cand_vals_);
    l0::Mem hci(ctx_, l0::MemKind::Host, size_t(verify) * kTopLogits * sizeof(uint32_t), 64);
    h_cand_ids_usm_.swap(hci);
    l0::Mem hcv(ctx_, l0::MemKind::Host, size_t(verify) * kTopLogits * sizeof(float), 64);
    h_cand_vals_usm_.swap(hcv);
    l0::Mem cs = dev_alloc(ctx_, size_t(verify) * chunks * sizeof(float));
    cs.swap(d_cand_sum_);
    l0::Mem hcs(ctx_, l0::MemKind::Host, size_t(verify) * chunks * sizeof(float), 64);
    h_cand_sum_usm_.swap(hcs);
  }

  cpu_rows_.resize(capacity_);
  {
    l0::Mem he(ctx_, l0::MemKind::Host, capacity_ * size_t(d.dim) * sizeof(uint16_t), 64);
    h_embed_usm_.swap(he);
    l0::Mem hs(ctx_, l0::MemKind::Host, capacity_ * stepA_bytes + 64, 64);
    h_stepA_usm_.swap(hs);
    for (int s = 0; s < 2; ++s) {
      l0::Mem hpf(ctx_, l0::MemKind::Host, capacity_ * size_t(d.top_k) * sizeof(uint32_t) + 64, 64);
      std::memset(hpf.ptr(), 0, capacity_ * size_t(d.top_k) * sizeof(uint32_t) + 64);
      h_pf_usm_[s].swap(hpf);
    }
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

void Mistral5Engine::init_dynamic_vram() {
  const auto& d = model_.desc;
  dynamic_vram_ = model_.plan.options.dynamic_vram && d.moe_layers > 0 && d.expert_latent == 768 &&
                  d.expert_inter == 4096 && d.num_experts == 512;
  if (!dynamic_vram_) return;

  if (const char* env = std::getenv("B70_M5_PROMO_COLD"); env && *env) {
    const unsigned long v = std::strtoul(env, nullptr, 10);
    if (v >= 1 && v <= 16) promo_thresh_cold_ = uint32_t(v);
  }
  if (const char* env = std::getenv("B70_M5_PROMO_MARGIN"); env && *env) {
    const unsigned long v = std::strtoul(env, nullptr, 10);
    if (v >= 1 && v <= 32) promo_margin_ = uint32_t(v);
  }
  if (const char* env = std::getenv("B70_M5_PROMO_COPIES"); env && *env) {
    const unsigned long v = std::strtoul(env, nullptr, 10);
    if (v >= 1 && v <= kHostProm + kHostEvict) promo_copies_lm_ = uint32_t(v);
  }
  if (const char* env = std::getenv("B70_M5_PROMO_DRAFT_COPIES"); env && *env) {
    const unsigned long v = std::strtoul(env, nullptr, 10);
    if (v <= kHostProm + kHostEvict) promo_copies_draft_ = uint32_t(v);
  }

  evict_w1_paired_ = cpu::mxfp4_bf16(cpu_isa_);
  const size_t exp_bytes = d.mxfp4_expert_bytes();
  l0::Mem stage = dev_alloc(ctx_, kPromoteRing * exp_bytes);
  d_promote_stage_.swap(stage);
  l0::Mem evict = dev_alloc(ctx_, kPromoteRing * exp_bytes);
  d_evict_stage_.swap(evict);
  l0::Mem hstage(ctx_, l0::MemKind::Host, kHostProm * exp_bytes, 4096);
  std::memset(hstage.ptr(), 0, kHostProm * exp_bytes);
  h_promote_stage_.swap(hstage);
  l0::Mem hevict(ctx_, l0::MemKind::Host, kHostEvict * exp_bytes, 4096);
  std::memset(hevict.ptr(), 0, kHostEvict * exp_bytes);
  h_evict_stage_.swap(hevict);
  promote_events_ = std::make_unique<l0::SyncEventPool>(ctx_, std::vector<const l0::Context*>{&ctx_}, 3 * kPromoteRing);
  pending_promos_.reserve(1024);

  vram_cache_.resize(d.moe_layers + 1);
  auto setup_layer = [&](uint32_t layer_idx, uint32_t block_idx, bool is_draft, const loader::M5MoeWeights& moe) {
    auto& vc = vram_cache_[layer_idx];
    vc.block_idx = block_idx;
    vc.is_draft = is_draft;
    vc.is_dsa = !is_draft && model_.blocks[block_idx].spec.mixer == model::M5MixerKind::Dsa;
    vc.capacity = moe.vram_slots;
    vc.empty_slots = vc.capacity;
    vc.slot_owner.assign(vc.capacity, -1);
    vc.slot_promo_ep.assign(vc.capacity, 0);
    vc.heat.assign(d.num_experts, 0);
    vc.last_ep.assign(d.num_experts, 0);
    vc.inflight.assign(d.num_experts, 0);
    for (uint32_t e = 0; e < d.num_experts && e < moe.host_vram_slot_map.size(); ++e) {
      const int32_t vs = moe.host_vram_slot_map[e];
      if (vs >= 0 && uint32_t(vs) < vc.capacity) {
        vc.slot_owner[vs] = int32_t(e);
        if (vc.empty_slots > 0) --vc.empty_slots;
      }
    }
  };
  for (uint32_t bi = 0; bi < model_.blocks.size(); ++bi) {
    if (model_.blocks[bi].spec.ffn == model::M5FfnKind::Moe) {
      setup_layer(model_.blocks[bi].spec.moe_idx, bi, false, model_.blocks[bi].moe);
    }
  }
  if (max_drafts() > 0 && model_.draft.moe.vram_slots > 0) {
    setup_layer(d.moe_layers, 0, true, model_.draft.moe);
  }
  promo_miss_seen_.assign(d.num_experts, 0);
}

int32_t Mistral5Engine::pick_vram_victim(uint32_t layer_idx, uint32_t cand_exp, bool for_commit) const {
  const auto& vc = vram_cache_[layer_idx];
  if (vc.capacity == 0) return -1;
  const uint32_t cand_heat = vc.heat[cand_exp];
  // 1. Empty slot (e.g. draft layer warming up): admit on first touch.
  for (uint32_t v = 0; v < vc.capacity; ++v) {
    if (vc.slot_owner[v] < 0) return int32_t(v);
  }
  // 2. Untouched static slot (heat == 0): evict highest slot index first (coldest m5_profile.bin prior).
  for (int32_t v = int32_t(vc.capacity) - 1; v >= 0; --v) {
    const int32_t owner = vc.slot_owner[v];
    if (owner >= 0 && vc.heat[owner] == 0) {
      if (cand_heat >= promo_thresh_cold_ || (for_commit && cand_heat >= 1)) return v;
      return -1;
    }
  }
  // 3. Active slot: find coldest slot outside its 4-epoch cooldown window.
  int32_t best_v = -1;
  uint32_t best_h = UINT32_MAX;
  uint32_t best_ep = UINT32_MAX;
  for (int32_t v = int32_t(vc.capacity) - 1; v >= 0; --v) {
    const int32_t owner = vc.slot_owner[v];
    if (owner < 0) return v;
    if (vc.epoch - vc.slot_promo_ep[v] < 4u) continue;
    const uint32_t h = vc.heat[owner];
    const uint32_t ep = vc.last_ep[owner];
    if (h < best_h || (h == best_h && ep < best_ep)) {
      best_h = h;
      best_ep = ep;
      best_v = v;
    }
  }
  if (best_v < 0) return -1;
  const uint32_t margin = for_commit ? 1u : promo_margin_;
  if (cand_heat >= best_h + margin) return best_v;
  return -1;
}

void Mistral5Engine::poll_vram_promotions(int32_t skip_layer, bool allow_swizzle, uint32_t max_commits,
                                          bool force_wait, bool only_draft) {
  if (!dynamic_vram_) return;
  const size_t exp_bytes = model_.desc.mxfp4_expert_bytes();
  // Step 1: harvest completed D2H copies into host_evict_q_ and immediately free the VRAM ring slot
  // so copy_cl_ can begin the next H2D without waiting for the CPU memcpy back to slab_.
  for (uint32_t s = 0; s < kPromoteRing; ++s) {
    auto& slot = promote_ring_[s];
    if (slot.state != PromoteSlot::State::CopyingD2H) continue;
    const bool ready = force_wait ? promote_events_->host_wait(2 * kPromoteRing + s, 5'000'000'000ULL)
                                  : promote_events_->signalled(2 * kPromoteRing + s);
    if (!ready) continue;
    if (slot.host_idx >= 0 && uint32_t(slot.host_idx) < kHostEvict) {
      host_evict_q_[slot.host_idx].state = HostEvictSlot::State::ReadyForRam;
    }
    slot.ram_slot = UINT32_MAX;
    slot.evicted_exp = -1;
    slot.host_idx = -1;
    slot.state = PromoteSlot::State::Free;
  }
  // If force_wait (reset/shutdown), finalize all ReadyForRam evictions immediately so zero pins leak.
  if (force_wait) {
    for (uint32_t eh = 0; eh < kHostEvict; ++eh) {
      auto& ev = host_evict_q_[eh];
      if (ev.state != HostEvictSlot::State::ReadyForRam) continue;
      if (ev.ram_slot != UINT32_MAX && ev.evicted_exp >= 0) {
        uint8_t* dst_ram = model_.host_experts.detach_pinned_slot(ev.ram_slot, ev.layer_idx, ev.exp_id);
        if (dst_ram) {
          std::memcpy(dst_ram, h_evict_stage_.as<uint8_t>() + size_t(eh) * exp_bytes, exp_bytes);
          model_.host_experts.attach_detached_slot(ev.ram_slot, ev.layer_idx, uint32_t(ev.evicted_exp),
                                                   evict_w1_paired_);
        }
      }
      ev.ram_slot = UINT32_MAX;
      ev.evicted_exp = -1;
      ev.state = HostEvictSlot::State::Free;
    }
  }
  // Step 2: harvest completed GPU swaps; launch zero-userptr async D2H DMA into a free host_evict_q_ slot.
  for (uint32_t s = 0; s < kPromoteRing; ++s) {
    auto& slot = promote_ring_[s];
    if (slot.state != PromoteSlot::State::Swizzling) continue;
    const bool ready = force_wait ? promote_events_->host_wait(kPromoteRing + s, 5'000'000'000ULL)
                                  : promote_events_->signalled(kPromoteRing + s);
    if (!ready) continue;
    if (!force_wait && !slot.is_draft && slot.evicted_exp >= 0 && slot.ram_slot != UINT32_MAX) {
      uint32_t eh = kHostEvict;
      for (uint32_t i = 0; i < kHostEvict; ++i) {
        if (host_evict_q_[i].state == HostEvictSlot::State::Free) {
          eh = i;
          break;
        }
      }
      if (eh == kHostEvict) continue;  // wait until pump_vram_promotions drains ReadyForRam slots
      const uint8_t* src_ev = d_evict_stage_.as<uint8_t>() + size_t(s) * exp_bytes;
      uint8_t* dst_h = h_evict_stage_.as<uint8_t>() + size_t(eh) * exp_bytes;
      host_evict_q_[eh] = {HostEvictSlot::State::InFlightD2H, slot.layer_idx, slot.exp_id, slot.evicted_exp,
                           slot.ram_slot};
      promote_events_->host_reset(2 * kPromoteRing + s);
      copy_cl_.copy(dst_h, src_ev, exp_bytes, promote_events_->handle(2 * kPromoteRing + s));
      slot.host_idx = int32_t(eh);
      slot.state = PromoteSlot::State::CopyingD2H;
      continue;
    }
    if (slot.ram_slot != UINT32_MAX) {
      auto& store = slot.is_draft ? model_.draft_experts : model_.host_experts;
      store.unpin_slot(slot.ram_slot);
      slot.ram_slot = UINT32_MAX;
    }
    slot.evicted_exp = -1;
    slot.host_idx = -1;
    slot.state = PromoteSlot::State::Free;
  }
  // Step 3: harvest completed H2D PCIe copies and immediately release their host_prom_q_ slot.
  for (uint32_t s = 0; s < kPromoteRing; ++s) {
    auto& slot = promote_ring_[s];
    if (slot.state != PromoteSlot::State::CopyingH2D) continue;
    const bool ready = force_wait ? promote_events_->host_wait(s, 5'000'000'000ULL)
                                  : promote_events_->signalled(s);
    if (!ready) continue;
    if (slot.host_idx >= 0 && uint32_t(slot.host_idx) < kHostProm) {
      host_prom_q_[slot.host_idx].ram_slot = UINT32_MAX;
      host_prom_q_[slot.host_idx].state = HostPromoteSlot::State::Free;
      slot.host_idx = -1;
    }
    if (slot.is_draft && slot.ram_slot != UINT32_MAX) {
      model_.draft_experts.unpin_slot(slot.ram_slot);
      slot.ram_slot = UINT32_MAX;
    }
    slot.state = PromoteSlot::State::CopiedH2D;
  }
  // Step 4: commit copied experts onto imm_ (hidden inside CPU AVX-512 windows).
  uint32_t committed = 0;
  for (uint32_t s = 0; s < kPromoteRing; ++s) {
    auto& slot = promote_ring_[s];
    if (slot.state != PromoteSlot::State::CopiedH2D) continue;
    auto& vc = vram_cache_[slot.layer_idx];
    auto cancel = [&] {
      if (slot.ram_slot != UINT32_MAX) {
        auto& store = slot.is_draft ? model_.draft_experts : model_.host_experts;
        store.unpin_slot(slot.ram_slot);
        slot.ram_slot = UINT32_MAX;
      }
      vc.inflight[slot.exp_id] = 0;
      slot.evicted_exp = -1;
      slot.host_idx = -1;
      slot.state = PromoteSlot::State::Free;
    };
    if (force_wait) {
      cancel();
      continue;
    }
    if (!allow_swizzle || committed >= max_commits || int32_t(slot.layer_idx) == skip_layer ||
        (only_draft && !slot.is_draft))
      continue;

    auto& bw = slot.is_draft ? model_.draft : model_.blocks[slot.block_idx];
    if (bw.moe.host_vram_slot_map[slot.exp_id] >= 0) {
      cancel();
      continue;
    }
    const int32_t vslot = pick_vram_victim(slot.layer_idx, slot.exp_id, true);
    if (vslot < 0) {
      cancel();
      continue;
    }
    const int32_t old_exp = vc.slot_owner[vslot];
    const uint8_t* src_dev = d_promote_stage_.as<uint8_t>() + size_t(s) * exp_bytes;
    uint8_t* dst_dev = bw.moe.vram_pool.as<uint8_t>() + size_t(vslot) * exp_bytes;
    promote_events_->host_reset(kPromoteRing + s);

    if (!slot.is_draft && old_exp >= 0 && slot.ram_slot != UINT32_MAX) {
      uint8_t* ev_dev = d_evict_stage_.as<uint8_t>() + size_t(s) * exp_bytes;
      k_unswizzle_expert_->arg_ptr(0, dst_dev);
      k_unswizzle_expert_->arg_ptr(1, ev_dev);
      k_unswizzle_expert_->arg(2, uint32_t(evict_w1_paired_));
      trace_launch(*k_unswizzle_expert_, 2304u, 1, 1, "moe_vram", "m5_unswizzle_expert", 1);
    }

    k_swizzle_expert_->arg_ptr(0, src_dev);
    k_swizzle_expert_->arg_ptr(1, dst_dev);
    k_swizzle_expert_->arg(2, slot.layout_flags);
    trace_launch(*k_swizzle_expert_, 2304u, 1, 1, "moe_vram", "m5_swizzle_expert", 1);

    auto* dev_map = bw.moe.vram_slot_map.as<int32_t>();
    if (old_exp >= 0) {
      trace_fill(dev_map + old_exp, 0xFFFFFFFFu, sizeof(int32_t), "vram_map_evict");
      bw.moe.host_vram_slot_map[old_exp] = -1;
    }
    imm_.fill(dev_map + slot.exp_id, uint32_t(vslot), sizeof(int32_t), promote_events_->handle(kPromoteRing + s));
    bw.moe.host_vram_slot_map[slot.exp_id] = vslot;
    if (old_exp < 0 && vc.empty_slots > 0) --vc.empty_slots;
    vc.slot_owner[vslot] = int32_t(slot.exp_id);
    vc.slot_promo_ep[vslot] = vc.epoch;
    vc.inflight[slot.exp_id] = 0;
    slot.evicted_exp = old_exp;
    slot.state = PromoteSlot::State::Swizzling;
    ++vram_promotions_;
    ++committed;
  }
  // Step 5: continuously refill any Free VRAM ring slots from pre-staged host_prom_q_ entries
  // onto copy_cl_ (~1.5 us, zero CPU memcpy!) so promotions stream across all 28 MoE blocks.
  if (force_wait) {
    for (uint32_t ph = 0; ph < kHostProm; ++ph) {
      auto& hp = host_prom_q_[ph];
      if (hp.state != HostPromoteSlot::State::Staged) continue;
      if (hp.ram_slot != UINT32_MAX) {
        auto& store = hp.is_draft ? model_.draft_experts : model_.host_experts;
        store.unpin_slot(hp.ram_slot);
        hp.ram_slot = UINT32_MAX;
      }
      vram_cache_[hp.layer_idx].inflight[hp.exp_id] = 0;
      hp.state = HostPromoteSlot::State::Free;
    }
    for (const auto& cand : pending_promos_) {
      vram_cache_[cand.layer_idx].inflight[cand.exp_id] = 0;
    }
    pending_promos_.clear();
  } else {
    for (uint32_t s = 0; s < kPromoteRing; ++s) {
      if (promote_ring_[s].state != PromoteSlot::State::Free) continue;
      uint32_t best_ph = kHostProm;
      uint64_t best_score = 0;
      for (uint32_t ph = 0; ph < kHostProm; ++ph) {
        auto& hp = host_prom_q_[ph];
        if (hp.state != HostPromoteSlot::State::Staged) continue;
        const auto& bw = hp.is_draft ? model_.draft : model_.blocks[hp.block_idx];
        auto& vc = vram_cache_[hp.layer_idx];
        if (bw.moe.host_vram_slot_map[hp.exp_id] >= 0 || pick_vram_victim(hp.layer_idx, hp.exp_id, false) < 0) {
          if (hp.ram_slot != UINT32_MAX) {
            auto& store = hp.is_draft ? model_.draft_experts : model_.host_experts;
            store.unpin_slot(hp.ram_slot);
            hp.ram_slot = UINT32_MAX;
          }
          vc.inflight[hp.exp_id] = 0;
          hp.state = HostPromoteSlot::State::Free;
          continue;
        }
        const uint64_t sc = (vc.empty_slots > 0 ? (1ULL << 40) : 0ULL) +
                            (vc.is_dsa ? 3ULL : 2ULL) * uint64_t(vc.heat[hp.exp_id]) + 1ULL;
        if (sc > best_score) {
          best_score = sc;
          best_ph = ph;
        }
      }
      if (best_ph == kHostProm) break;
      auto& hp = host_prom_q_[best_ph];
      const uint8_t* hsrc = h_promote_stage_.as<uint8_t>() + size_t(best_ph) * exp_bytes;
      promote_events_->host_reset(s);
      copy_cl_.copy(d_promote_stage_.as<uint8_t>() + size_t(s) * exp_bytes, hsrc, exp_bytes,
                    promote_events_->handle(s));
      hp.state = HostPromoteSlot::State::InFlightH2D;
      promote_ring_[s] = {PromoteSlot::State::CopyingH2D, hp.is_draft, hp.layer_idx, hp.block_idx, hp.exp_id,
                          -1, hp.ram_slot, hp.layout_flags, int32_t(best_ph)};
    }
  }
}

void Mistral5Engine::record_vram_candidates(uint32_t layer_idx, uint32_t block_idx, bool is_draft,
                                            std::span<const uint32_t> miss_ids) {
  if (!dynamic_vram_ || miss_ids.empty()) return;
  auto& vc = vram_cache_[layer_idx];
  if (vc.capacity == 0) return;
  const auto& bw = is_draft ? model_.draft : model_.blocks[block_idx];
  for (uint32_t e : miss_ids) {
    if (bw.moe.host_vram_slot_map[e] >= 0 || vc.inflight[e] || promo_miss_seen_[e]) continue;
    promo_miss_seen_[e] = 1;
    promo_miss_ids_.push_back(e);
    if (pick_vram_victim(layer_idx, e, false) >= 0 && pending_promos_.size() < 1024u) {
      pending_promos_.push_back({layer_idx, block_idx, e, is_draft});
      vc.inflight[e] = 1;
    }
  }
  for (uint32_t e : promo_miss_ids_) promo_miss_seen_[e] = 0;
  promo_miss_ids_.clear();
}

void Mistral5Engine::pump_vram_promotions(uint32_t max_copies, double budget_ms, bool prioritize_empty) {
  if (!dynamic_vram_ || max_copies == 0) return;
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "cpu_moe",
                                      "vram_promo_pump");
  const auto t_start = std::chrono::steady_clock::now();
  auto over_budget = [&] {
    return budget_ms > 0.0 &&
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count() >= budget_ms;
  };
  poll_vram_promotions(-1, false, 0, false);
  const size_t exp_bytes = model_.desc.mxfp4_expert_bytes();
  uint32_t copies_used = 0;

  // Helper: 8-thread parallel memcpy between slab_ and pinned Host USM (~120 us per 3.34 MB expert).
  auto parallel_copy = [&](uint8_t* dst, const uint8_t* src, size_t n) {
    auto job = [&](unsigned tid, unsigned nt) {
      const size_t chunk = (n + nt - 1) / nt;
      const size_t off = size_t(tid) * chunk;
      if (off < n) std::memcpy(dst + off, src + off, std::min(chunk, n - off));
    };
    const auto wfn = [](void* p, unsigned t, unsigned n) { (*static_cast<decltype(job)*>(p))(t, n); };
    cpu_pool_->run(wfn, &job);
  };

  // Phase A: ALWAYS drain all ReadyForRam slots in host_evict_q_ first so recently evicted
  // VRAM experts immediately return to Host RAM (preventing phantom NVMe misses and pin stalls).
  for (uint32_t eh = 0; eh < kHostEvict && copies_used < max_copies; ++eh) {
    if (copies_used > 0 && over_budget()) break;
    auto& ev = host_evict_q_[eh];
    if (ev.state != HostEvictSlot::State::ReadyForRam) continue;
    if (ev.ram_slot != UINT32_MAX && ev.evicted_exp >= 0) {
      uint8_t* dst_ram = model_.host_experts.detach_pinned_slot(ev.ram_slot, ev.layer_idx, ev.exp_id);
      if (dst_ram) {
        parallel_copy(dst_ram, h_evict_stage_.as<uint8_t>() + size_t(eh) * exp_bytes, exp_bytes);
        model_.host_experts.attach_detached_slot(ev.ram_slot, ev.layer_idx, uint32_t(ev.evicted_exp),
                                                 evict_w1_paired_);
        ++copies_used;
      }
    }
    ev.ram_slot = UINT32_MAX;
    ev.evicted_exp = -1;
    ev.state = HostEvictSlot::State::Free;
  }

  // Phase B: rank queued candidates globally across all layers by descending DSA-weighted heat
  // and stage remaining copy budget into the 10-slot pinned Host USM queue (host_prom_q_),
  // immediately kicking off copy_cl_ H2D for any free VRAM ring slots.
  if (!pending_promos_.empty() && copies_used < max_copies) {
    if (pending_promos_.size() > 1) {
      std::sort(pending_promos_.begin(), pending_promos_.end(), [&](const PendingPromo& a, const PendingPromo& b) {
        const auto& va = vram_cache_[a.layer_idx];
        const auto& vb = vram_cache_[b.layer_idx];
        if (prioritize_empty) {
          const bool ae = va.empty_slots > 0;
          const bool be = vb.empty_slots > 0;
          if (ae != be) return ae;
        }
        const uint64_t sa = (va.is_dsa ? 3ULL : 2ULL) * uint64_t(va.heat[a.exp_id]);
        const uint64_t sb = (vb.is_dsa ? 3ULL : 2ULL) * uint64_t(vb.heat[b.exp_id]);
        return sa > sb;
      });
    }
    size_t idx = 0;
    for (; idx < pending_promos_.size() && copies_used < max_copies; ++idx) {
      if (copies_used > 0 && over_budget()) break;
      const auto cand = pending_promos_[idx];
      auto& vc = vram_cache_[cand.layer_idx];
      const auto& bw = cand.is_draft ? model_.draft : model_.blocks[cand.block_idx];
      if (bw.moe.host_vram_slot_map[cand.exp_id] >= 0 || pick_vram_victim(cand.layer_idx, cand.exp_id, false) < 0) {
        vc.inflight[cand.exp_id] = 0;
        continue;
      }
      uint32_t free_ph = kHostProm;
      for (uint32_t ph = 0; ph < kHostProm; ++ph) {
        if (host_prom_q_[ph].state == HostPromoteSlot::State::Free) {
          free_ph = ph;
          break;
        }
      }
      if (free_ph == kHostProm) break;
      auto& store = cand.is_draft ? model_.draft_experts : model_.host_experts;
      const auto pe = store.pin_slot(cand.is_draft ? 0u : cand.layer_idx, cand.exp_id);
      if (!pe.ptr) {
        vc.inflight[cand.exp_id] = 0;
        continue;
      }
      uint8_t* hdst = h_promote_stage_.as<uint8_t>() + size_t(free_ph) * exp_bytes;
      parallel_copy(hdst, pe.ptr, exp_bytes);
      ++copies_used;
      host_prom_q_[free_ph] = {HostPromoteSlot::State::Staged, cand.is_draft, cand.layer_idx, cand.block_idx,
                               cand.exp_id, pe.slot, pe.layout_flags};
      // Launch copy_cl_ H2D immediately if a VRAM ring slot is free so PCIe DMA overlaps with subsequent copies.
      for (uint32_t s = 0; s < kPromoteRing; ++s) {
        if (promote_ring_[s].state == PromoteSlot::State::Free) {
          promote_events_->host_reset(s);
          copy_cl_.copy(d_promote_stage_.as<uint8_t>() + size_t(s) * exp_bytes, hdst, exp_bytes,
                        promote_events_->handle(s));
          host_prom_q_[free_ph].state = HostPromoteSlot::State::InFlightH2D;
          promote_ring_[s] = {PromoteSlot::State::CopyingH2D, cand.is_draft, cand.layer_idx, cand.block_idx,
                              cand.exp_id, -1, pe.slot, pe.layout_flags, int32_t(free_ph)};
          break;
        }
      }
    }
    // Retain up to 24 highest-priority unstaged candidates across lm_head -> logits_draft_q2 -> Block 2
    // so subsequent free GPU shadows keep feeding the 16-slot Host USM queue continuously.
    constexpr size_t kKeepPending = 24;
    const size_t keep_end = std::min(pending_promos_.size(), idx + kKeepPending);
    for (size_t j = keep_end; j < pending_promos_.size(); ++j) {
      vram_cache_[pending_promos_[j].layer_idx].inflight[pending_promos_[j].exp_id] = 0;
    }
    if (idx < keep_end) {
      std::move(pending_promos_.begin() + std::ptrdiff_t(idx),
                pending_promos_.begin() + std::ptrdiff_t(keep_end), pending_promos_.begin());
      pending_promos_.resize(keep_end - idx);
    } else {
      pending_promos_.clear();
    }
  } else {
    constexpr size_t kKeepPending = 24;
    if (pending_promos_.size() > kKeepPending) {
      for (size_t j = kKeepPending; j < pending_promos_.size(); ++j) {
        vram_cache_[pending_promos_[j].layer_idx].inflight[pending_promos_[j].exp_id] = 0;
      }
      pending_promos_.resize(kKeepPending);
    }
  }
  // Kick off any newly freed D2H/H2D slots onto copy_cl_ right away.
  poll_vram_promotions(-1, false, 0, false);
}

void Mistral5Engine::reset() {
  model_.host_experts.drain_prefetch();
  poll_vram_promotions(-1, false, 0, true);
  for (auto& vc : vram_cache_) {
    for (auto& h : vc.heat) h >>= 2;
  }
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
  top_logits_valid_ = false;
  top_sum_valid_ = false;
}

void Mistral5Engine::linear(const loader::M5Linear& lin, const void* x, void* out, uint32_t rows, bool split,
                            const char* label, float clamp_scale) {
  const bool i4 = lin.kind == model::M5DenseWeights::Int4;
  // Wide INT4 projections (gdp_wqkv_gate N=18432, lm_head) saturate all Xe-cores without a 4-way
  // K-split barrier and cut x-vector reloads 4x. Depends only on N so M=1/M=4/M=32 match bitwise.
  split = (i4 && lin.N <= 8192) || (!i4 && split && lin.N <= 12288);
  auto& k = dpas_ ? *k_dpas_ : *k_linear_;
  k.arg_ptr(0, lin.weight.ptr());
  k.arg_ptr(1, lin.scales.ptr());
  k.arg_ptr(2, x);
  k.arg_ptr(3, out);
  k.arg(4, lin.K);
  k.arg(5, lin.N);
  k.arg(6, rows);
  k.arg(7, uint32_t(i4));
  if (!dpas_) {
    k.arg(8, uint32_t(split));
    k.arg(9, clamp_scale);
  } else {
    k.arg(8, clamp_scale);
  }
  trace_launch(k, lin.N / (!dpas_ && split ? 16 : 64), cdiv(rows, dpas_ ? 8 : 4), 1, "linear", label, rows);
}

void Mistral5Engine::bf16_linear(const loader::M5Bf16Linear& lin, const void* x, void* out, uint32_t rows,
                                 const char* label) {
  if (lin.N <= 128u && (lin.K % 512u) == 0u) {
    k_gemv_bf16_ksplit_->arg_ptr(0, lin.weight.ptr());
    k_gemv_bf16_ksplit_->arg_ptr(1, x);
    k_gemv_bf16_ksplit_->arg_ptr(2, out);
    k_gemv_bf16_ksplit_->arg(3, lin.K);
    k_gemv_bf16_ksplit_->arg(4, lin.N);
    k_gemv_bf16_ksplit_->arg(5, rows);
    trace_launch(*k_gemv_bf16_ksplit_, lin.N, cdiv(rows, 4), 1, "linear", label, rows);
    return;
  }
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
  auto shortcut_gate_down = [&] {
    read_norm(read, m.shortcut_norm_w, d_h_shortcut_.ptr(), rows, "m5_shortcut_read_norm");
    auto& k = *k_gate_down_;
    const bool bf16 = !model_.plan.options.int8_gate;
    const uint32_t gate_bits = bf16 ? 16u : (m.gate_i8.kind == model::M5DenseWeights::Int4 ? 4u : 8u);
    const uint32_t down_bits = m.down_proj.kind == model::M5DenseWeights::Int4 ? 4u : 8u;
    const uint32_t gate_groups = bf16 ? d.num_experts / 4u : m.gate_i8.N / 16u;
    const uint32_t down_groups = m.down_proj.N / 16u;
    k.arg_ptr(0, d_h_shortcut_.ptr());
    k.arg_ptr(1, (bf16 ? m.gate.weight : m.gate_i8.weight).ptr());
    k.arg_ptr(2, bf16 ? read.ptr() : m.gate_i8.scales.ptr());
    k.arg_ptr(3, m.down_proj.weight.ptr());
    k.arg_ptr(4, m.down_proj.scales.ptr());
    k.arg_ptr(5, d_route_logits_.ptr());
    k.arg_ptr(6, latent);
    k.arg_ptr(7, d_latent_bf16_.ptr());
    k.arg(8, rows);
    k.arg(9, gate_bits);
    k.arg(10, down_bits);
    trace_launch(k, gate_groups + down_groups, cdiv(rows, 4), 1, "moe", "m5_gate_down", rows);
  };
  auto shortcut_up = [&] {
    k_rmsnorm_add_->arg_ptr(0, d_gpu_y_f32_.ptr());
    k_rmsnorm_add_->arg_ptr(1, d_cpu_y_f32_.ptr());
    k_rmsnorm_add_->arg(2, uint32_t(cpu != 0));
    k_rmsnorm_add_->arg_ptr(3, m.latent_norm_w.ptr());
    k_rmsnorm_add_->arg_ptr(4, d_routed_norm_bf16_.ptr());
    k_rmsnorm_add_->arg(5, d.expert_latent);
    k_rmsnorm_add_->arg(6, d.norm_eps);
    trace_launch(*k_rmsnorm_add_, 1, rows, 1, "moe", "m5_rmsnorm_f32_add", rows);
    auto& k = *k_up_wide_write_;
    const uint32_t bits = m.up_proj.kind == model::M5DenseWeights::Int4 ? 4u : 8u;
    k.arg_ptr(0, d_streams_.ptr());
    k.arg_ptr(1, d_routed_norm_bf16_.ptr());
    k.arg_ptr(2, m.up_proj.weight.ptr());
    k.arg_ptr(3, m.up_proj.scales.ptr());
    k.arg_ptr(4, d_ffn_out_f32_.ptr());
    k.arg_ptr(5, ff.write_logit.ptr());
    k.arg_ptr(6, ff.ret_logit.ptr());
    k.arg(7, d.max_forget);
    k.arg(8, rows);
    k.arg(9, bits);
    trace_launch(k, m.up_proj.N / 16u, cdiv(rows, 4), 1, "moe", "m5_up_wide_write", rows);
  };

  const loader::M5BlockWeights* pf_next = nullptr;
  const uint32_t my_pf_seq = ++pf_seq_;
  auto& pf_buf = h_pf_usm_[my_pf_seq & 1u];
  auto* pf_ids = pf_buf.as<uint32_t>();
  auto* pf_flag = pf_buf.as<uint32_t>() + pf_buf.size() / 4 - 1;
  std::atomic_ref<uint32_t> pf_ready_flag(*pf_flag);
  const bool want_early_pf = [&] {
    if (!prefetch_enabled_ || dpas_ || draft || !moe || rows < 2u ||
        bw.spec.block_idx + 1u >= model_.blocks.size())
      return false;
    const auto& nb = model_.blocks[bw.spec.block_idx + 1u];
    if (nb.spec.ffn != model::M5FfnKind::Moe) return false;
    const uint32_t resident = nb.moe.vram_slots + model_.host_experts.layer_ram_count(nb.spec.moe_idx);
    return resident + 32u < d.num_experts;
  }();

  auto emit_mixer_and_shared = [&] {
    read_norm(bw.attn_conn.read_logit, bw.attn_norm_w, d_h_attn_.ptr(), rows, "attn_read_norm");
    run_mixer(bw, pos, rows);
    if (bw.spec.ffn == model::M5FfnKind::None) {
      wide_write(bw.attn_conn, d_mixer_out_f32_, false, rows, "attn_wide_write");
      return;
    }

    k_wide_write_read_->arg_ptr(0, d_streams_.ptr());
    k_wide_write_read_->arg_ptr(1, d_mixer_out_f32_.ptr());
    k_wide_write_read_->arg_ptr(2, bw.attn_conn.write_logit.ptr());
    k_wide_write_read_->arg_ptr(3, bw.attn_conn.ret_logit.ptr());
    k_wide_write_read_->arg_ptr(4, ff.read_logit.ptr());
    k_wide_write_read_->arg_ptr(5, bw.ffn_norm_w.ptr());
    k_wide_write_read_->arg_ptr(6, d_h_ffn_.ptr());
    k_wide_write_read_->arg(7, d.dim);
    k_wide_write_read_->arg(8, d.max_forget);
    k_wide_write_read_->arg(9, d.norm_eps);
    trace_launch(*k_wide_write_read_, 1, rows, 1, "wide_res", "attn_write_ffn_read_norm", rows);

    // Speculative cross-layer NVMe prefetching (L -> L+1): launch Block L+1's lightweight router
    // immediately after attn_write_ffn_read_norm (~170 us before emit_vram_experts ends) using the
    // updated post-mixer d_streams_ and dead d_routed_out_f32_ scratch, so predicted NVMe-cold IDs
    // arrive on Host USM early enough to hide 300-600 us of NVMe latency behind Block L's CPU work.
    if (want_early_pf) {
      pf_next = &model_.blocks[bw.spec.block_idx + 1u];
      const auto& mn = pf_next->moe;
      read_norm(mn.shortcut_read_logit, mn.shortcut_norm_w, d_h_shortcut_.ptr(), rows, "pf_read_norm");
      const bool bf16_g = !model_.plan.options.int8_gate;
      const uint32_t gate_bits = bf16_g ? 16u : (mn.gate_i8.kind == model::M5DenseWeights::Int4 ? 4u : 8u);
      const uint32_t down_bits = mn.down_proj.kind == model::M5DenseWeights::Int4 ? 4u : 8u;
      const uint32_t gate_groups = bf16_g ? d.num_experts / 4u : mn.gate_i8.N / 16u;
      auto& kg = *k_gate_down_;
      kg.arg_ptr(0, d_h_shortcut_.ptr());
      kg.arg_ptr(1, (bf16_g ? mn.gate.weight : mn.gate_i8.weight).ptr());
      kg.arg_ptr(2, bf16_g ? mn.shortcut_read_logit.ptr() : mn.gate_i8.scales.ptr());
      kg.arg_ptr(3, mn.down_proj.weight.ptr());
      kg.arg_ptr(4, mn.down_proj.scales.ptr());
      kg.arg_ptr(5, d_route_logits_.ptr());
      kg.arg_ptr(6, latent);
      kg.arg_ptr(7, d_latent_bf16_.ptr());
      kg.arg(8, rows);
      kg.arg(9, gate_bits);
      kg.arg(10, down_bits);
      trace_launch(kg, gate_groups, cdiv(rows, 4), 1, "moe", "m5_pf_gate", rows);
      auto* d_pf_ids = d_routed_out_f32_.as<uint32_t>();
      auto* d_pf_w = d_routed_out_f32_.as<float>() + routes;
      const size_t pf_stride_u32 = (size_t(capacity_) * d.top_k + 63u) & ~size_t(63u);
      auto* pf_nb = d_vram_union_meta_.as<uint32_t>();
      k_route_->arg_ptr(0, d_route_logits_.ptr());
      k_route_->arg_ptr(1, mn.router_biases.ptr());
      k_route_->arg_ptr(2, d_pf_ids);
      k_route_->arg_ptr(3, d_pf_w);
      k_route_->arg(4, d.routed_scale);
      k_route_->arg(5, uint32_t(d.router_bias_score_space));
      k_route_->arg_ptr(6, mn.vram_slot_map.ptr());
      k_route_->arg_ptr(7, pf_nb);
      k_route_->arg_ptr(8, pf_nb + 64);
      k_route_->arg_ptr(9, pf_nb + 64 + pf_stride_u32);
      k_route_->arg_ptr(10, pf_nb + 64 + 2 * pf_stride_u32);
      k_route_->arg(11, 0u);
      trace_launch(*k_route_, 1, rows, 1, "moe", "m5_pf_route", rows);
      trace_copy(pf_ids, d_pf_ids, routes * sizeof(uint32_t), "copy_pf_ids_d2h");
      trace_fill(pf_flag, my_pf_seq, sizeof(uint32_t), "fill_pf_flag");
    }

    const auto& w1 = moe ? m.shared_w1 : bw.dense.w1;
    const auto& w2 = moe ? m.shared_w2 : bw.dense.w2;
    linear(w1, d_h_ffn_.ptr(), d_ffn_h_bf16_.ptr(), rows, true, moe ? "shared_w1_relu2" : "dense_w1_relu2", d.clamp_scale);
    linear(w2, d_ffn_h_bf16_.ptr(), d_ffn_out_f32_.ptr(), rows, true, moe ? "shared_w2" : "dense_w2");
  };

  auto emit_vram_experts = [&](bool force_zero) {
    if (!force_zero) {
      if (dpas_) {
        k_f32_to_bf16_->arg_ptr(0, latent);
        k_f32_to_bf16_->arg_ptr(1, d_latent_bf16_.ptr());
        k_f32_to_bf16_->arg(2, uint32_t(elements));
        trace_launch(*k_f32_to_bf16_, cdiv(elements, 256), 1, 1, "moe_vram", "m5_f32_to_bf16", rows);
      }

      // Alias y_part [rows * 10 * 768 f32] inside d_qkvg_f32_ (dead after run_mixer);
      // union metadata + compact W1->W2 non-zero block masks live in d_vram_union_meta_.
      auto* scratch_bytes = d_qkvg_f32_.as<uint8_t>();
      const size_t max_batches = size_t(rows) * d.top_k;
      const size_t stride_u32 = (size_t(capacity_) * d.top_k + 63u) & ~size_t(63u);
      auto* d_nb = d_vram_union_meta_.as<uint32_t>();
      auto* d_bvslot = d_nb + 64;
      auto* d_bcnt = d_bvslot + stride_u32;
      auto* d_brs = d_bcnt + stride_u32;
      auto* d_bnz = reinterpret_cast<uint16_t*>(d_brs + 4 * stride_u32);

      if (rows > 1) {
        k_vram_union_->arg_ptr(0, ids);
        k_vram_union_->arg_ptr(1, m.vram_slot_map.ptr());
        k_vram_union_->arg(2, rows);
        k_vram_union_->arg_ptr(3, d_nb);
        k_vram_union_->arg_ptr(4, d_bvslot);
        k_vram_union_->arg_ptr(5, d_bcnt);
        k_vram_union_->arg_ptr(6, d_brs);
        trace_launch(*k_vram_union_, 1, 1, 1, "moe_vram", "m5_vram_union", rows);
      }

      k_exp_w1_->arg_ptr(0, d_latent_bf16_.ptr());
      k_exp_w1_->arg_ptr(1, d_nb);
      k_exp_w1_->arg_ptr(2, d_bvslot);
      k_exp_w1_->arg_ptr(3, d_bcnt);
      k_exp_w1_->arg_ptr(4, d_brs);
      k_exp_w1_->arg_ptr(5, m.vram_pool.ptr());
      k_exp_w1_->arg_ptr(6, d_exp_h_bf16_.ptr());
      k_exp_w1_->arg(7, d.clamp_scale);
      k_exp_w1_->arg_ptr(8, d_bnz);
      trace_launch(*k_exp_w1_, d.expert_inter / 64, uint32_t(max_batches), 1, "moe_vram", "m5_mxfp4_expert_w1", rows);

      k_exp_w2_->arg_ptr(0, d_exp_h_bf16_.ptr());
      k_exp_w2_->arg_ptr(1, d_nb);
      k_exp_w2_->arg_ptr(2, d_bvslot);
      k_exp_w2_->arg_ptr(3, d_bcnt);
      k_exp_w2_->arg_ptr(4, d_brs);
      k_exp_w2_->arg_ptr(5, m.vram_pool.ptr());
      k_exp_w2_->arg_ptr(6, scratch_bytes);
      k_exp_w2_->arg_ptr(7, d_bnz);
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
    if (!dpas_) {
      shortcut_gate_down();
    } else {
      read_norm(read, m.shortcut_norm_w, d_h_shortcut_.ptr(), rows, "m5_shortcut_read_norm");
      if (model_.plan.options.int8_gate)
        linear(m.gate_i8, d_h_shortcut_.ptr(), d_route_logits_.ptr(), rows, true, "moe_gate_i8");
      else bf16_linear(m.gate, d_h_shortcut_.ptr(), d_route_logits_.ptr(), rows, "moe_gate_bf16");
      linear(m.down_proj, d_h_shortcut_.ptr(), latent, rows, true, "moe_down_proj");
    }
    const size_t r_stride_u32 = (size_t(capacity_) * d.top_k + 63u) & ~size_t(63u);
    auto* r_nb = d_vram_union_meta_.as<uint32_t>();
    auto* r_bvslot = r_nb + 64;
    auto* r_bcnt = r_bvslot + r_stride_u32;
    auto* r_brs = r_bcnt + r_stride_u32;
    const uint32_t fuse_union = (rows == 1 && m.vram_slots > 0) ? 1u : 0u;
    k_route_->arg_ptr(0, d_route_logits_.ptr());
    k_route_->arg_ptr(1, m.router_biases.ptr());
    k_route_->arg_ptr(2, ids);
    k_route_->arg_ptr(3, weights);
    k_route_->arg(4, d.routed_scale);
    k_route_->arg(5, uint32_t(d.router_bias_score_space));
    k_route_->arg_ptr(6, m.vram_slot_map.ptr());
    k_route_->arg_ptr(7, r_nb);
    k_route_->arg_ptr(8, r_bvslot);
    k_route_->arg_ptr(9, r_bcnt);
    k_route_->arg_ptr(10, r_brs);
    k_route_->arg(11, fuse_union);
    trace_launch(*k_route_, 1, rows, 1, "moe", fuse_union ? "m5_route_union" : "m5_route", rows);

    // In-order submission makes the host-visible stamp follow the entire pack.
    auto* flag = h_stepA_usm_.as<uint32_t>() + h_stepA_usm_.size() / 4 - 1;
    std::atomic_ref<uint32_t> done(*flag);
    done.store(0, std::memory_order_relaxed);
    stepA_flow = common::chrome_trace::enabled() ? common::chrome_trace::next_flow_id() : 0;
    trace_copy(host_ids, ids, bytes, "copy_stepA_d2h");
    trace_fill(flag, 1, sizeof(uint32_t), "fill_stepA_flag", stepA_flow);

    if (presubmit) {
      emit_mixer_and_shared();
      emit_vram_experts(m.vram_slots == 0);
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

    if (dynamic_vram_ && slot < vram_cache_.size() && vram_cache_[slot].capacity > 0) {
      auto& vc = vram_cache_[slot];
      ++vc.epoch;
      vc.decay_accum += rows;
      if (vc.decay_accum >= 128u) {
        vc.decay_accum = 0;
        for (auto& h : vc.heat) h >>= 1;
      }
    }
    uint32_t raw_miss_buf[64 * 10];
    uint32_t raw_miss_cnt = 0;
    for (uint32_t r = 0; r < rows; ++r) {
      auto& row = cpu_rows_[r];
      row = {host_x + r * d.expert_latent, host_y + r * d.expert_latent, 0, {}, {}};
      for (uint32_t k = r * d.top_k; k < (r + 1) * d.top_k; ++k) {
        const auto id = host_ids[k];
        if (!draft) ++route_counts_[size_t(slot) * d.num_experts + id];
        if (dynamic_vram_ && slot < vram_cache_.size() && vram_cache_[slot].capacity > 0) {
          auto& vc = vram_cache_[slot];
          if (vc.heat[id] < 65535u) ++vc.heat[id];
          vc.last_ep[id] = vc.epoch;
        }
        if (m.host_vram_slot_map[id] >= 0) ++gpu;
        else {
          row.index[row.count] = id;
          row.weight[row.count++] = host_w[k];
          if (raw_miss_cnt < 640u) raw_miss_buf[raw_miss_cnt++] = id;
          ++cpu;
        }
      }
    }
    vram_hits_ += gpu;
    host_evals_ += cpu;

    // Commit finished async VRAM swaps onto imm_ right behind presubmit ONLY when CPU has enough
    // experts (>= 3, or >= 2*rows) to provide a >= 300 us CPU window where the ~60 us GPU swap hides for free.
    const bool hide_gpu_swap = (cpu >= std::max(3u, 2u * rows));
    const uint32_t max_swaps = (cpu >= std::max(12u, 6u * rows)) ? 3u : ((cpu >= std::max(6u, 4u * rows)) ? 2u : 1u);
    if (cpu > 0 && presubmit) {
      poll_vram_promotions(int32_t(slot), hide_gpu_swap, max_swaps, false);
    }
    if (!presubmit) {
      emit_mixer_and_shared();
      if (bw.spec.ffn == model::M5FfnKind::None) return;
      if (!moe) {
        wide_write(ff, d_ffn_out_f32_, false, rows, "dense_wide_write");
        return;
      }
      emit_vram_experts(gpu == 0);
      if (cpu > 0) poll_vram_promotions(int32_t(slot), hide_gpu_swap, max_swaps, false);
    }

    uint64_t cpu_done_flow = 0;
    std::atomic<bool> pf_dispatched{false};
    auto poll_pf = [&]() {
      if (!pf_next || pf_dispatched.load(std::memory_order_relaxed)) return;
      if (pf_ready_flag.load(std::memory_order_acquire) != my_pf_seq) return;
      if (!pf_dispatched.exchange(true, std::memory_order_acq_rel)) {
        model_.host_experts.try_prefetch(pf_next->spec.moe_idx, {pf_ids, routes}, rows, d.top_k,
                                         pf_next->moe.host_vram_slot_map);
      }
    };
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
                                            h_cpu_scratch_, *cpu_pool_, pf_next != nullptr, poll_pf);
      poll_pf();
      acc_fetch_ms_ += overlap;
      acc_cpu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() - overlap;
      cpu_done_flow = common::chrome_trace::enabled() ? common::chrome_trace::next_flow_id() : 0;
      if (cpu_done_flow) {
        common::chrome_trace::flow_start(cpu_done_flow, common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain,
                                         "handoff", "cpu_to_gpu", common::chrome_trace::now_us());
      }
      trace_copy(d_cpu_y_f32_.ptr(), host_y, elements * sizeof(float), "copy_cpu_y_h2d", cpu_done_flow, 0);
      if (raw_miss_cnt > 0) {
        record_vram_candidates(slot, bw.spec.block_idx, draft, {raw_miss_buf, raw_miss_cnt});
      }
    }

    if (!dpas_) {
      shortcut_up();
      // While draft_block still has empty VRAM slots, commit up to 2 ready H2D draft experts
      // immediately (~18 us each, no unswizzle) so the next draft step hits VRAM and frees ring slots.
      const bool warmup_draft = draft && dynamic_vram_ && !vram_cache_.empty() && vram_cache_.back().is_draft &&
                                vram_cache_.back().empty_slots > 0;
      poll_vram_promotions(-1, warmup_draft, warmup_draft ? 2u : 0u, false, true);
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
    poll_vram_promotions(-1, false, 0, false);
    return;
  }

  // Non-MoE blocks (dense FFN or mixer-only)
  emit_mixer_and_shared();
  if (bw.spec.ffn == model::M5FfnKind::Dense) {
    wide_write(ff, d_ffn_out_f32_, false, rows, "dense_wide_write");
  }
  // Blocks 0 (dense), 1 (dense), and 2 (ffn=None) queue ~540 us of pure GPU work with zero CPU MoE.
  // Use ~260 us of that free shadow (otherwise spent spinning in Block 3's ~416 us stepA_spin_wait)
  // to finalize ReadyForRam D2H evictions and stage more hot VRAM promotions.
  if (block2_shadow_enabled_ && !draft && !dpas_ && bw.spec.block_idx == 2u) {
    const bool draft_empty = !vram_cache_.empty() && vram_cache_.back().is_draft && vram_cache_.back().empty_slots > 0;
    pump_vram_promotions(draft_empty ? 4u : 3u, 0.26, draft_empty);
  }
  poll_vram_promotions(-1, false, 0, false);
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

void Mistral5Engine::forward(std::span<const uint32_t> ids, bool prompt, bool head, bool prefetch_sample,
                             float sample_temp) {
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
  if (max_drafts() && !verifying_) {
    // Rewrite the speculative keys with target hidden rows. Only the next
    // pair depends on the preceding chunk, whose hidden row lives at h[0].
    // During speculative verification (verifying_), defer this until step_many()
    // knows `keep` so rejected rows do zero draft_kv work and lm_head starts earlier.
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
    logits(h + (verifying_ ? 1 : rows) * d.dim, verifying_ ? rows : 1, false, false, prefetch_sample, sample_temp);
    logit_row_ = verifying_ ? rows - 1 : 0;
    pending_ = h_next_id_usm_.as<uint32_t>()[logit_row_];
  } else {
    pump_vram_promotions(promo_copies_lm_);
    imm_.host_synchronize();
    trace_drain();
  }
  pos_ += rows;
  steps_ += rows;
}

uint32_t Mistral5Engine::step(uint32_t token_id, bool prefetch_sample, float sample_temp) {
  forward({&token_id, 1}, false, true, prefetch_sample, sample_temp);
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

std::vector<uint32_t> Mistral5Engine::step_many(uint32_t k, uint32_t anchor, const Sample& sample, bool fixed_k,
                                                float sample_temp) {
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
  return verify_burst(ids, sample, step_t0, nvme0, vram0, host0, sample_temp);
}

std::vector<uint32_t> Mistral5Engine::step_verify(uint32_t anchor, std::span<const uint32_t> drafts,
                                                  const Sample& sample, float sample_temp) {
  if (pos_ == max_len_) throw std::runtime_error("Mistral5Engine: sequence exceeded max_len");
  common::chrome_trace::ScopedSpan sv_sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "step",
                                         "m5_step_verify");
  const double step_t0 = common::chrome_trace::enabled() ? common::chrome_trace::now_us() : 0.0;
  const uint64_t nvme0 = model_.host_experts.nvme_misses();
  const uint64_t vram0 = vram_hits_, host0 = host_evals_;
  const uint32_t limit = std::min<uint32_t>({uint32_t(drafts.size()), max_drafts(), max_len_ - pos_ - 1});
  std::vector<uint32_t> ids;
  ids.reserve(1 + limit);
  ids.push_back(anchor);
  ids.insert(ids.end(), drafts.begin(), drafts.begin() + limit);
  return verify_burst(ids, sample, step_t0, nvme0, vram0, host0, sample_temp);
}

std::vector<uint32_t> Mistral5Engine::verify_burst(std::vector<uint32_t>& ids, const Sample& sample, double step_t0,
                                                   uint64_t nvme0, uint64_t vram0, uint64_t host0,
                                                   float sample_temp) {
  const auto& d = model_.desc;
  const auto& draft = model_.draft;
  last_drafts_ = uint32_t(ids.size()) - 1;
  verify_start_ = pos_;
  forward(ids, false, true, bool(sample), sample_temp);
  uint32_t keep = 1;
  auto* predictions = h_next_id_usm_.as<uint32_t>();
  bool inflight_next = false;
  for (;; ++keep) {
    logit_row_ = keep - 1;
    if (sample) {
      if (!model_.plan.options.funnel_head && !top_logits_valid_ && keep < ids.size()) {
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
  if (verifying_) {
    // Update draft KV cache only for the `keep` accepted rows (skips rejected suffix work)
    // and advance h[0] = h[keep] asynchronously on imm_ before the next draft step.
    auto* h = d_hidden_.as<uint16_t>();
    const uint32_t skip = verify_start_ == 0;
    if (keep > skip) {
      trace_block_ = 99;
      project_draft(d_embed_.as<uint16_t>() + skip * d.dim, h + skip * d.dim, keep - skip);
      read_norm(draft.attn_conn.read_logit, draft.attn_norm_w, d_h_attn_.ptr(), keep - skip, "draft_kv_read_norm");
      run_mixer(draft, verify_start_ + skip, keep - skip, true);
      trace_block_ = -1;
    }
    if (keep == ids.size()) {
      trace_copy(h, h + keep * d.dim, d.dim * 2, "copy_last_hidden");
    }
  }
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

M5Stats Mistral5Engine::stats() const {
  M5Stats s;
  s.vram_expert_hits = vram_hits_;
  s.host_expert_evals = host_evals_;
  s.ram_hits = model_.host_experts.ram_hits();
  s.nvme_misses = model_.host_experts.nvme_misses();
  s.vram_promotions = vram_promotions_;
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
  vram_hits_ = host_evals_ = vram_promotions_ = steps_ = drafted_ = accepted_ = 0;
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
