#include "common/chrome_trace.h"
#include "l0/gpu_trace.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <print>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#include "common/round_parts.h"
#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/error.h"
#include "l0/kernel.h"
#include "l0/module.h"
#include "loader/qwen4exp_layout.h"
#include "loader/qwen4exp_ple_hash.h"
#include "runtime/prefill/profile.h"
#include "runtime/qwen4exp/qwen4exp_capture.h"
#include "runtime/qwen4exp/qwen4exp_media.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace runtime::qwen4exp {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
}  // namespace

struct Qwen4ExpEngine::Stage {
  // `spec`: the verify rows (`rows`: the head's 16-row list's, the drafter's 4) and the GDN pending rows
  Stage(l0::Context& c, const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, uint32_t max_len,
        bool spec, uint32_t rows)
      : ctx(c), buffers(c, d, p, dev, max_len, spec, nullptr, rows, l0::MemKind::Device), queue(c), fence(queue),
        imm(l0::CmdList::immediate(c)), ctl_host(c, l0::MemKind::Host, sizeof(Control)),
        ctl(ctl_host.as<Control>()), ctl_in(l0::CmdList::regular(c)), ctl_out(l0::CmdList::regular(c)),
        held_in(l0::CmdList::regular(c)), held_out(l0::CmdList::regular(c)) {
    std::memset(ctl, 0, sizeof(Control));
    buffers.control_host = ctl;
    ctl_in.copy(buffers.control.ptr(), ctl, sizeof(Control));
    ctl_in.close();
    ctl_out.copy(ctl, buffers.control.ptr(), sizeof(Control));
    ctl_out.close();
    held_in.copy(buffers.control.ptr(), ctl, sizeof(Control));
    held_in.close();
    held_out.copy(ctl, buffers.control.ptr(), sizeof(Control));
    held_out.close();
  }
  // the device's Control in device memory, the host's copy in host memory: each captured list copies it in first and
  // back last (Qwen4ExpBuffers::control_host), a list from elsewhere (the drafter's, the prompt pass's head) is
  // bracketed by push() / pull() or, in the same submission, by ctl_in / ctl_out - the host never touches a page the
  // device holds
  void push() { imm.copy(buffers.control.ptr(), ctl, sizeof(Control)); }
  void pull() { imm.copy(ctl, buffers.control.ptr(), sizeof(Control)); }
  // Diagnostic only. Snapshot the live table after the fence so partially refilled scratch and idle
  // requests count only while their copies are visible. One u32 row count, then u16 ids with bit 15 = host.
  const char* trace = std::getenv("B70_Q4_TRACE");
  void trace_routes(const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& d, uint32_t rows) {
    if (!trace || !*trace || d.dense()) return;
    std::vector<uint32_t> routes(buffers.routes.size() / 4);
    imm.copy(routes.data(), buffers.routes.ptr(), buffers.routes.size());
    std::vector<uint64_t> table;
    if (part.expert_table) {
      table.resize(part.expert_table->size() / 8);
      imm.copy(table.data(), part.expert_table->ptr(), table.size() * 8);
    }
    std::vector<uint16_t> ids;
    for (uint32_t l = 0; l < d.layers; ++l) {
      const auto& layer = part.layer(l);
      const uint64_t lo = layer.mirror ? reinterpret_cast<uint64_t>(layer.mirror->ptr()) : 0;
      const uint64_t hi = layer.mirror ? lo + layer.mirror->size() : 0;
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t k = 0; k < d.top_k; ++k) {
          const uint32_t e = routes[buffers.route_off(l) / 4 + r * kRouteWords + kernels::qwen4exp::route::kIds + k];
          if (e >= d.experts) throw std::runtime_error("invalid expert in B70_Q4_TRACE");
          const uint64_t addr = table.empty() ? 0 : table[size_t(l) * 2 * d.experts + e];
          ids.push_back(uint16_t(e | (addr >= lo && addr < hi ? 0x8000 : 0)));
        }
    }
    static std::mutex trace_mu;
    const std::lock_guard lock(trace_mu);
    std::ofstream out(trace, std::ios::binary | std::ios::app);
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint16_t));
    out.close();
    if (!out) throw std::runtime_error("cannot write B70_Q4_TRACE");
  }
  l0::Context& ctx;
  Qwen4ExpBuffers buffers;
  l0::Queue queue;
  l0::Fence fence;
  mutable l0::CmdList imm;
  l0::Mem ctl_host;
  Control* ctl;
  l0::CmdList ctl_in, ctl_out;   // push() and pull() as lists, put around the draft list in its submission
  l0::CmdList held_in, held_out;   // the same around the draft submitted behind a verify
  std::optional<l0::Fence> held_fence;   // a row set's: that draft's submission
  bool commit_pending = false;    // a deferred commit's list (wide_commit) not yet submitted
  std::optional<CapturedStep> step, inj_step;
  // the decode and verify lists with the CPU's hand-offs (CpuExperts::on(M) picks them per step).
  std::optional<CapturedStep> step_cpu;
  // Optional hardware GPU timestamp events for Chrome DevTools traces (allocated only when B70_CHROME_TRACE is set).
  struct TraceList {
    std::unique_ptr<ProfileEvents> prof;
    std::vector<std::string> labels;
  };
  std::unique_ptr<l0::GpuClockAnchor> trace_anchor;
  std::unordered_map<ze_command_list_handle_t, TraceList> trace_profs;
  TraceList* trace_prof_for(ze_command_list_handle_t h) {
    if (!trace_anchor) return nullptr;
    auto it = trace_profs.find(h);
    return it == trace_profs.end() ? nullptr : &it->second;
  }
  bool reset_trace_prof(TraceList* tl) noexcept {
    if (!tl || !tl->prof) return false;
    try {
      for (l0::Event& ev : tl->prof->events) ev.reset();
      return true;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "chrome_trace: event reset failed: %s\n", e.what());
      return false;
    }
  }
  void emit_trace_prof(const TraceList* tl, const char* cat) noexcept {
    if (!tl || !tl->prof || !trace_anchor) return;
    try {
      trace_anchor->maybe_recalibrate();
      if (!trace_anchor->valid()) return;
      const size_t n_ev = std::min(tl->prof->events.size(), tl->labels.size());
      for (size_t i = 0; i < n_ev; ++i) {
        const auto [s_raw, e_raw] = tl->prof->events[i].raw_timestamps();
        const double s_us = trace_anchor->to_host_us(s_raw);
        const double d_us = trace_anchor->duration_us(s_raw, e_raw);
        common::chrome_trace::complete(common::chrome_trace::kPidGpu, trace_anchor->gpu_tid(), cat, tl->labels[i],
                                       s_us, d_us);
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "chrome_trace: timestamp query failed: %s\n", e.what());
    }
  }
  std::vector<CapturedStep> verify_cpu;
  // with the MTP head: the verify lists at M = 1..4 and (the last device) the draft steps; the
  // GDN flush list (the committed rows into the state).
  std::vector<CapturedStep> verify, drafts;
  std::optional<CapturedStep> flush;
  // The 16-row verify list, the 8-row ones (M = 5..8: eight[M - 5]) and their commit list, and the host Controls the
  // commit list reads (the main model's; the head's on the last device).
  std::optional<CapturedStep> wide, wide_cpu, wide_commit;
  std::vector<CapturedStep> eight, eight_cpu;
  std::unique_ptr<l0::Mem> commit_ctl, commit_hctl;
  std::unique_ptr<TopLogits> top;   // read_top_logits_into's kernels (the last device; made and warmed at load)
  StepTopLogits step_top;           // a row set's: rows_top
};

Qwen4ExpEngine::Stage& Qwen4ExpEngine::st() const { return *q().st; }

Qwen4ExpEngine::Qwen4ExpEngine(l0::Context& ctx, loader::Q4LoadedModel model, uint32_t max_len, bool debug_tap,
                               const PipelineOptions& opt, const CaptureOptions& cap, CpuExperts::Mode cpu_experts,
                               TapDrafter* drafter, const CpuExperts* cpu_pool_of)
    : model_(std::move(model)), max_len_(max_len), opt_(opt), cap_(cap), drafter_(drafter) {
  const model::Qwen4ExpDesc& d = model_.desc;
  const model::Q4Placement& p = model_.placement;
  model::validate(p, d);
  layer_slice_ = prefill_layer_slice();
  top_variant_ = TopLogits::variant(d.vocab, d.vocab_used);
  if (model_.max_len != max_len)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the model was loaded with max_len " +
                             std::to_string(model_.max_len) + " but the engine was asked for " + std::to_string(max_len) +
                             " - the RoPE table and the KV are one number");
  if (p.devices != 1 || p.tp || model_.parts.size() != 1)
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: " + std::to_string(model_.parts.size()) +
                                " loaded part(s), a " + std::to_string(p.devices) + "-device placement - the engine "
                                "runs one card (two cards: Qwen4ExpTpEngine)");
  // the MTP head (the loader's) - read the switches before anything is allocated.
  const bool mtp = model_.mtp;
  const loader::Q4DevicePart& part = model_.parts[0];
  if (mtp && (!part.mtp || !part.mtp_fc || !part.mtp_mixer))
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the model says mtp but the card holds no head");
  const uint32_t seqs = d.seqs;
  if (seqs == 0) throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: desc.seqs must be >= 1");
  if (drafter_ && mtp)
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: the DFlash drafter serves in place of the MTP head "
                                "(load without the head)");
  if (seqs > max_seqs(1))
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: " + std::to_string(seqs) + " requests, at most " +
                                std::to_string(max_seqs(1)) + " on one card");
  const bool spec = mtp || drafter_;
  const uint32_t spec_rows = mtp ? kWideRows : kDfRows;
  sub_block_ = runtime::prefix_sub_block(kBlock);
  if (pooled(d)) {   // several requests: one KV page pool (the head's in it), one host pool for all
    kv_pool_ = std::make_unique<Qwen4ExpPool>(ctx, d, p, 0, max_len, mtp ? &d : nullptr);
    pool_.emplace(pool_pages(d, max_len), seqs, kv_pages(max_len));
  }
  if (debug_tap) tap_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, tap_bytes(d));
  // several requests: a drafter session each, its verify lists' taps its own
  if (drafter_ && seqs > 1) drafter_->add_turn_sessions(ctx, seqs);
  // each request built in turn as the selected one (request 0 selected last)
  for (seq_ = 0; seq_ < seqs; ++seq_) {
    seqs_.push_back(std::make_unique<Seq>());
    q().index = seq_;
    if (drafter_) drafter_->select(seq_);
    q().st = std::make_unique<Stage>(ctx, d, p, 0, max_len, spec, spec_rows);
    Stage& s = st();
    if (!top_variant_.empty()) {   // the candidate kernels built and launched once here (TopLogits::warm)
      s.top = std::make_unique<TopLogits>(ctx, top_variant_, d.vocab);
      s.top->warm(s.imm, s.buffers.logits.ptr(), s.buffers.attn_part.ptr(), s.buffers.attn_part.size());
    }
    if (kv_pool_) {   // its KV in the pool, through its page table
      s.buffers.pool = kv_pool_.get();
      s.buffers.pages = kv_pool_->table(seq_);
    }
    if (model_.ple_reader) {   // --n-gram-location ssd: the request's staging rows, bound by its lists' gathers
      q().ple = std::make_unique<Q4PleStage>(ctx, *model_.ple_reader, d, s.buffers.rows);
      q().ple_ready = std::make_unique<l0::SyncEvent>(ctx, std::vector<const l0::Context*>{&ctx});
      s.buffers.ple_stage = q().ple->rows();
      s.buffers.ple_ready = q().ple_ready->handle();
    }
    if (seq_ == 0) {
      if (d.has_ple()) ple_init();
      expert_check();
      if (cpu_experts == CpuExperts::Mode::All && !CpuExperts::has_host_experts(model_))   // asked for by name
        std::fprintf(stderr, "experts: every routed expert is on the cards, so there is nothing for the CPU to compute "
                     "(--host-experts cpu has no effect)\n");
    } else if (d.has_ple()) {
      ple_consts();   // the request's own scratch
    }
    // the CPU route only at its widths, or asked for by name (which refuses any other model)
    if (cpu_experts != CpuExperts::Mode::Off && CpuExperts::has_host_experts(model_) &&
        (CpuExperts::built_for(model_.desc) || cpu_experts == CpuExperts::Mode::All))
      q().cpu = std::make_unique<CpuExperts>(std::vector<l0::Context*>{&ctx}, model_, cpu_experts,
                                             seq_ ? seqs_[0]->cpu.get() : cpu_pool_of);
    const auto build_traced = [&](ListSpec ls, const MtpBinding* hb = nullptr, l0::Mem* tap = nullptr) {
      std::unique_ptr<ProfileEvents> prof;
      if (s.trace_anchor && !ls.prof) {
        prof = std::make_unique<ProfileEvents>(s.ctx);
        ls.prof = prof.get();
      }
      CapturedStep built = build(s.ctx, model_, part, s.buffers, tap, nullptr, ls, hb);
      if (prof) s.trace_profs.emplace(built.list.handle(), Stage::TraceList{std::move(prof), built.labels});
      return built;
    };
    if (common::chrome_trace::enabled()) s.trace_anchor = std::make_unique<l0::GpuClockAnchor>(s.ctx);
    // the plain step takes the verify lists' override too: under force_linear Gemv verify(0) binds gemv where the
    // shape has a one-row gemm_sm row (kernels::pool_plain_tuning), so a plain step left on that row parts from it
    {
      ListSpec ls;
      ls.opt = cap_;
      s.step.emplace(build_traced(ls, nullptr, tap_.get()));
      if (q().cpu) {
        ls.cpu = q().cpu.get();
        s.step_cpu.emplace(build_traced(ls, nullptr, tap_.get()));
      }
    }
    if (mtp) {
      q().mtp = std::make_unique<Qwen4ExpMtpBuffers>(s.ctx, d, max_len, kWideRows);
      if (kv_pool_) q().mtp->pool = kv_pool_.get();
      q().mtp_bind.bufs = q().mtp.get();
      q().mtp_bind.embed = part.embed->ptr();   // the table in host RAM
      for (uint32_t M = 1; M <= kVerifyRows; ++M) {
        ListSpec ls;
        ls.kind = ListKind::Verify;
        ls.M = M;
        ls.opt = cap_;
        s.verify.push_back(build_traced(ls, &q().mtp_bind));
        if (q().cpu) {
          ls.cpu = q().cpu.get();
          s.verify_cpu.push_back(build_traced(ls, &q().mtp_bind));
        }
      }
      {
        ListSpec ls;
        ls.kind = ListKind::GdnFlush;
        s.flush.emplace(build(s.ctx, model_, part, s.buffers, nullptr, nullptr, ls));
      }
      // The 16-row verify list, where its binaries are built (B70_VERIFY_M8): one marker names the block.
      // (a shape set's own; none for a dense model, whose MLP has no 16-row form)
      wide_ = !d.dense() &&
              std::ifstream(kernels::path(kernels::qwen4exp::wide_qsa_variant(kWideRows, kernels::qwen4exp::shapes(d)))).good();
      if (wide_) {
        ListSpec ls;
        ls.kind = ListKind::Wide;
        ls.M = kWideRows;
        ls.opt = cap_;
        s.wide.emplace(build_traced(ls, &q().mtp_bind));
        if (q().cpu) {
          ls.cpu = q().cpu.get();
          s.wide_cpu.emplace(build_traced(ls, &q().mtp_bind));
        }
      }
      for (uint32_t i = 0; i < kMaxDraft; ++i) {
        ListSpec ls;
        ls.kind = ListKind::Draft;
        ls.draft = i;
        ls.select = i == 0;   // steps 1.. reuse step 0's selection
        s.drafts.push_back(build_traced(ls, &q().mtp_bind));
      }
    }
    if (drafter_) {   // the tap verify lists at M = 1..4 (no head's KV pass) and the GDN flush list
      for (uint32_t M = 1; M <= kVerifyRows; ++M) {
        ListSpec ls;
        ls.kind = ListKind::Verify;
        ls.M = M;
        ls.opt = cap_;
        ls.df_taps = drafter_->taps().ptr();
        ls.df_layers = &drafter_->tap_layers();
        s.verify.push_back(build_traced(ls));
        if (q().cpu) {
          ls.cpu = q().cpu.get();
          s.verify_cpu.push_back(build_traced(ls));
        }
      }
      {
        ListSpec ls;
        ls.kind = ListKind::GdnFlush;
        s.flush.emplace(build(s.ctx, model_, part, s.buffers, nullptr, nullptr, ls));
      }
      if (seq_ == 0)   // one staging: a prefill runs alone
        df_staging_ = std::make_unique<l0::Mem>(s.ctx, l0::MemKind::Device,
                                                df_staging_bytes(d.hidden, uint32_t(drafter_->tap_layers().size()),
                                                                 df_staging_rows(drafter_->window(), d.seqs,
                                                                                 model_.pf_rows)));
    }
    // The 8-row verify lists at M = 5..8 (the drafter's 4..7 drafts; with the head for its tests only:
    // CaptureOptions::eight_rows), where their binaries are built (B70_VERIFY_M8): one marker names the block - a
    // binary with the shape set's own name (the indexer prep's is shared by sets of Flash-Next's indexer width, which
    // build no 8-row block).
    eight_ = (drafter_ || (mtp && cap_.eight_rows)) && !d.dense() &&
             std::ifstream(kernels::path(kernels::qwen4exp::hc_combine_norm_variant(
                               kDfRows, kernels::qwen4exp::HcSrc::Embed, 0, true, kernels::qwen4exp::shapes(d))))
                 .good();
    for (uint32_t M = kVerifyRows + 1; eight_ && M <= kDfRows; ++M) {
      ListSpec ls;
      ls.kind = ListKind::Wide;
      ls.M = M;
      ls.opt = cap_;
      if (drafter_) {
        ls.df_taps = drafter_->taps().ptr();
        ls.df_layers = &drafter_->tap_layers();
      }
      const MtpBinding* hb = mtp ? &q().mtp_bind : nullptr;
      s.eight.push_back(build_traced(ls, hb));
      if (q().cpu) {
        ls.cpu = q().cpu.get();
        s.eight_cpu.push_back(build_traced(ls, hb));
      }
    }
    // the wide-form lists' commit list
    if (wide_ || eight_) {
      s.commit_ctl = std::make_unique<l0::Mem>(s.ctx, l0::MemKind::Host, sizeof(Control));
      if (mtp) s.commit_hctl = std::make_unique<l0::Mem>(s.ctx, l0::MemKind::Host, sizeof(Control));
      std::memset(s.commit_ctl->ptr(), 0, sizeof(Control));
      if (s.commit_hctl) std::memset(s.commit_hctl->ptr(), 0, sizeof(Control));
      ListSpec cs;
      cs.kind = ListKind::WideCommit;
      cs.commit_ctl = s.commit_ctl->ptr();
      cs.commit_hctl = s.commit_hctl ? s.commit_hctl->ptr() : nullptr;
      s.wide_commit.emplace(build(s.ctx, model_, part, s.buffers, nullptr, nullptr, cs, mtp ? &q().mtp_bind : nullptr));
    }
    reset();
  }
  seq_ = 0;
  if (drafter_) drafter_->select(0);
}

void Qwen4ExpEngine::build_rows() {
  const model::Qwen4ExpDesc& d = model_.desc;
  const model::Q4Placement& p = model_.placement;
  const uint32_t seqs = uint32_t(seqs_.size());
  const kernels::qwen4exp::Q4Shapes& sh = kernels::qwen4exp::shapes(d);
  // several requests with the head or the drafter, where the rows' union-read MoE is built at the 16 rows
  const bool df = drafter_ != nullptr;
  if (rows_built() || (!q().mtp && !df) || seqs < 2 ||
      !std::ifstream(kernels::path(kernels::qwen4exp::rows_moe_variant(kWideRows, false, sh))).good())
    return;
  CpuExperts* const cpu = seqs_[0]->cpu.get();
  const auto has_cpu_bins = [&](uint32_t M) {
    return cpu != nullptr &&
           std::ifstream(kernels::path(kernels::qwen4exp::rows_moe_variant(M, true, sh, true))).good() &&
           std::ifstream(kernels::path(kernels::qwen4exp::route_variant(M, sh, true))).good();
  };
  const bool cpu16 = has_cpu_bins(kWideRows);
  const bool cpu8 = has_cpu_bins(kDfRows);
  const bool cpu32 = has_cpu_bins(kTpRows);
  group1_ = rows_group1(seqs);
  const auto stage = [&](RowSet& G, uint32_t rows) {
    G.st = std::make_unique<Stage>(stage_ctx(), d, p, 0, max_len_, true, rows);
    if (common::chrome_trace::enabled()) G.st->trace_anchor = std::make_unique<l0::GpuClockAnchor>(G.st->ctx);
    if (!top_variant_.empty()) {
      G.st->top = std::make_unique<TopLogits>(stage_ctx(), top_variant_, d.vocab);
      G.st->top->warm(G.st->imm, G.st->buffers.logits.ptr(), G.st->buffers.attn_part.ptr(),
                      G.st->buffers.attn_part.size());
    }
  };
  // a list a set of 2..4 requests of a group, its runs in slot order
  for (uint32_t g = 0; g < (group1_ ? 2u : 1u); ++g) {
    RowSet& G = groups_[g];
    stage(G, kWideRows);
    for (uint32_t set = 1; set < (1u << seqs); ++set) {
      std::vector<uint32_t> order;
      for (uint32_t r = 0; r < seqs; ++r)
        if (set >> r & 1) order.push_back(r);
      if (order.size() < 2 || order.size() * kVerifyRows > kWideRows ||
          std::ranges::any_of(order, [&](uint32_t r) { return group_of(r) != g; }))
        continue;
      std::vector<RowRun> rr;   // the MTP draft lists' runs
      for (uint32_t sq : order) rr.push_back({&seqs_[sq]->st->buffers, &seqs_[sq]->mtp_bind});
      G.lists.emplace(order, rows_list(g, order, kVerifyRows));
      if (cpu16) G.cpu_lists.emplace(order, rows_list(g, order, kVerifyRows, ~0u, kWideRows, cpu));
      if (df && eight_ && order.size() * kDfRows == kWideRows) {   // two requests: the 16 rows split 8 / 8
        G.lists8.emplace(order, rows_list(g, order, kDfRows));
        G.lists2.emplace(order, rows_list(g, order, kVerifyRows, ~0u, kDfRows));   // 4 rows each, 8 shared
        if (cpu16) G.cpu_lists8.emplace(order, rows_list(g, order, kDfRows, ~0u, kWideRows, cpu));
        if (cpu8) G.cpu_lists2.emplace(order, rows_list(g, order, kVerifyRows, ~0u, kDfRows, cpu));
      }
      if (df && eight_ && kDfRows + (order.size() - 1) * kVerifyRows == kWideRows)   // three: one at 8 rows
        for (uint32_t w : order) {
          G.lists84.emplace(std::pair{order, w}, rows_list(g, order, kVerifyRows, w));
          if (cpu16) G.cpu_lists84.emplace(std::pair{order, w}, rows_list(g, order, kVerifyRows, w, kWideRows, cpu));
        }
      if (df || order.size() > kMaxDraftRows) continue;
      for (uint32_t s = 0; s < kMaxDraft; ++s) {
        ListSpec ds;
        ds.kind = ListKind::Draft;
        ds.M = uint32_t(order.size());   // one row a request
        ds.draft = s;
        ds.select = s == 0;   // steps 1.. reuse step 0's selection, as each request's own draft lists
        ds.opt = cap_;
        ds.runs = rr;
        std::unique_ptr<ProfileEvents> prof;
        if (G.st->trace_anchor) {
          prof = std::make_unique<ProfileEvents>(G.st->ctx);
          ds.prof = prof.get();
        }
        CapturedStep built = build(G.st->ctx, model_, model_.parts[0], G.st->buffers, nullptr, nullptr, ds);
        if (prof) G.st->trace_profs.emplace(built.list.handle(), Stage::TraceList{std::move(prof), built.labels});
        rows_drafts_.emplace(std::pair{order, s}, std::move(built));
      }
    }
  }
  // a step over both groups beside the drafter: one 32-row list, request q's rows at q x 4 whichever requests step,
  // where its rows-form MoE and its GDN step over 8 runs are built (the tp card's design at one card's shapes). Not
  // built for Flash-Next: its weights (53.2 GB, 26.6 GB a tp card's half) are past one card's 33.6 GB, so it runs tp
  if (df && group1_ &&
      std::ifstream(kernels::path(kernels::qwen4exp::rows_moe_variant(kTpRows, false, sh))).good() &&
      std::ifstream(kernels::path(kernels::qwen4exp::gdn_defer_runs_variant(kVerifyRows, kTpRows / kVerifyRows, sh)))
          .good()) {
    stage(all_, kTpRows);
    all_.lists.emplace(every_slot(), rows_list(kAllRows, every_slot(), kVerifyRows, ~0u, kTpRows));
    // beside it the narrow lists (all_.narrow): a request at K 0 costs its 4 rows in every linear, the MoE and the head of
    // the 32-row list. Where the per-request launches' RUNS builds at their rows are built; the GDN step's runs of 1 or
    // 2 rows its 4-row build.
    const auto built = [&](uint32_t stride) {
      return std::ifstream(kernels::path(kernels::kv_paged(kernels::qwen4exp::runs_variant(
                 kernels::qwen4exp::qsa_variant(narrow_width(seqs, stride), false, sh), seqs))))
          .good();
    };
    narrow_ = built(1) && built(2);
    for (uint32_t stride = 1; narrow_ && stride <= 2; ++stride)
      all_.narrow.emplace(stride, rows_list(kAllRows, every_slot(), stride, ~0u, narrow_width(seqs, stride)));
    if (cpu32) all_.cpu_lists.emplace(every_slot(), rows_list(kAllRows, every_slot(), kVerifyRows, ~0u, kTpRows, cpu));
  }
}

void Qwen4ExpEngine::set_rows_reach(uint32_t positions) {
  rows_least_ = rows_reach_ = positions;
  const auto again = [](auto& lists) {
    for (auto& [key, step] : lists) step.reach = 0;
  };
  for (RowSet* G : {&groups_[0], &groups_[1], &all_})
    again(G->lists), again(G->lists8), again(G->lists2), again(G->lists84), again(G->narrow),
        again(G->cpu_lists), again(G->cpu_lists8), again(G->cpu_lists2), again(G->cpu_lists84);
}

CapturedStep Qwen4ExpEngine::rows_list(uint32_t g, const std::vector<uint32_t>& order, uint32_t rows, uint32_t wide,
                                       uint32_t M, CpuExperts* list_cpu) {
  std::vector<RowRun> rr;
  for (uint32_t sq : order)
    rr.push_back({&seqs_[sq]->st->buffers, drafter_ ? nullptr : &seqs_[sq]->mtp_bind, sq == wide ? kDfRows : rows});
  ListSpec ls;
  ls.kind = ListKind::Verify;
  ls.M = M;
  ls.opt = cap_;
  ls.runs = rr;
  ls.cpu = list_cpu;
  ls.reach = rows_reach_;
  if (drafter_) {
    const size_t tap_row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
    ls.df_taps = static_cast<uint8_t*>(drafter_->rows_taps().ptr()) + (g == kAllRows ? 0 : g * kWideRows) * tap_row;
    ls.df_layers = &drafter_->tap_layers();
  }
  RowSet& G = row_set(g);
  std::unique_ptr<ProfileEvents> prof;
  if (G.st->trace_anchor) {
    prof = std::make_unique<ProfileEvents>(G.st->ctx);
    ls.prof = prof.get();
  }
  CapturedStep built = build(G.st->ctx, model_, model_.parts[0], G.st->buffers, nullptr, nullptr, ls);
  if (prof) G.st->trace_profs.emplace(built.list.handle(), Stage::TraceList{std::move(prof), built.labels});
  return built;
}

thread_local uint64_t Qwen4ExpEngine::bound_serial_ = 0;
thread_local uint32_t Qwen4ExpEngine::bound_seq_ = 0;
thread_local const Qwen4ExpEngine* Qwen4ExpEngine::prefilling_ = nullptr;

void Qwen4ExpEngine::bind(uint32_t seq) {
  if (seq >= seqs_.size())
    throw std::out_of_range("runtime::qwen4exp::Qwen4ExpEngine::bind: request " + std::to_string(seq) + " of " +
                            std::to_string(seqs_.size()));
  bound_serial_ = serial_;
  bound_seq_ = seq;
}

void Qwen4ExpEngine::select(uint32_t seq) {
  if (seq >= seqs_.size())
    throw std::out_of_range("runtime::qwen4exp::Qwen4ExpEngine::select: request " + std::to_string(seq) + " of " +
                            std::to_string(seqs_.size()));
  seq_ = seq;
}

Qwen4ExpEngine::~Qwen4ExpEngine() {
  try {   // never free buffers under a running list
    draft_end();
    settle();
  } catch (...) {
  }
}

// The hash constants into ple_consts (written once; scratch is never zeroed), then the table's
// host pages read back by the device through the pointer table and held to the loader's page words.
void Qwen4ExpEngine::ple_init() {
  Stage& s = st();
  ple_consts();
  // q4_ple_check: one lane per 2 MiB page of every range (q[0..15], s[0..15]), the loader's order; --n-gram-location ssd
  // pins no q range (none of its pages, ptrs' q entries 0)
  const loader::Q4PleTable& t = model_.ple;
  const uint32_t H = uint32_t(t.s.size()), ranges = 2 * H;
  std::vector<uint32_t> first(ranges + 1, 0);
  for (uint32_t r = 0; r < ranges; ++r) {
    const l0::Mem* m = r < H ? (t.q.empty() ? nullptr : t.q[r].get()) : t.s[r - H].get();
    uint64_t pages = 0;
    while (m && pages * loader::kQ4PlePage + 8 <= m->size()) ++pages;
    first[r + 1] = first[r] + uint32_t(pages);
  }
  const uint32_t pages = first[ranges];
  if (pages != t.page_words.size())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the n-gram table records " +
                             std::to_string(t.page_words.size()) + " page words for " + std::to_string(pages) + " pages");
  l0::Mem fp(s.ctx, l0::MemKind::Device, first.size() * 4), out(s.ctx, l0::MemKind::Device, size_t(pages) * 8 + 8);
  s.imm.copy(fp.ptr(), first.data(), first.size() * 4);
  {
    const bool bf16s = t.scale == loader::Q4PleScale::Bf16;
    l0::Module mod(s.ctx, kernels::path(kernels::qwen4exp::ple_check_variant(bf16s, kernels::qwen4exp::shapes(model_.desc))));
    l0::Kernel k = mod.kernel("q4_ple_check");
    k.group_size(kernels::qwen4exp::kPleCheckWg);
    k.indirect_host();   // the ranges are reached through t.ptrs
    k.arg_ptr(0, t.ptrs->ptr());
    k.arg_ptr(1, fp.ptr());
    k.arg_ptr(2, out.ptr());
    k.arg<uint32_t>(3, pages);
    l0::CmdList list = l0::CmdList::regular(s.ctx);
    list.launch(k, (pages + kernels::qwen4exp::kPleCheckWg - 1) / kernels::qwen4exp::kPleCheckWg);
    list.close();
    s.queue.execute(list, &s.fence);
    s.fence.wait();
  }
  std::vector<uint64_t> got(pages);
  s.imm.copy(got.data(), out.ptr(), size_t(pages) * 8);
  for (uint32_t g = 0; g < pages; ++g)
    if (got[g] != t.page_words[g]) {
      uint32_t r = 0;
      while (r + 1 < ranges && first[r + 1] <= g) ++r;
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the device reads PLE host range " + std::to_string(r) +
                               " (" + (r < H ? "q" : "s") + "[" + std::to_string(r % H) + "]) page " +
                               std::to_string(g - first[r]) + " as a different word than the loader wrote - an aliased "
                               "or unmapped pinned page (the xe hazard)");
    }
  ple_pages_checked_ = pages;
}

void Qwen4ExpEngine::ple_consts() {
  const model::Qwen4ExpDesc& d = model_.desc;
  Stage& s = st();
  const std::array<uint64_t, 3> mult = loader::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed);
  const std::vector<uint64_t> sizes = loader::q4_ple_primes(d.ple_base, d.ple_heads, 0);
  const std::vector<uint64_t> offs = loader::q4_ple_offsets(sizes);
  std::vector<uint64_t> consts(kPleConsts, 0);
  for (uint32_t i = 0; i < 3; ++i) consts[i] = mult[i];
  for (uint32_t h = 0; h < d.ple_heads; ++h) {
    consts[3 + h] = sizes[h];
    consts[3 + d.ple_heads + h] = offs[h];
  }
  s.imm.copy(s.buffers.ple_consts.ptr(), consts.data(), consts.size() * 8);
}

// The expert tier's table form: the loader's sampled block words read through the table the MoE
// launches bind (q4_expert_check, with their host indirect-access flag), held to the checkpoint's.
// B70_Q4_EXPERT_CHECK=off skips it (tests only: the check's flagged kernel must not make the mirrors resident before
// the lists run, or a test could not catch a _TBL launch without the flag).
void Qwen4ExpEngine::expert_check() {
  if (const char* v = std::getenv("B70_Q4_EXPERT_CHECK"); v && std::string(v) == "off") return;
  const model::Qwen4ExpDesc& d = model_.desc;
  if (d.dense()) return;   // no routed experts: no table, nothing to check
  const auto t0 = std::chrono::steady_clock::now();
  {
    const loader::Q4DevicePart& P = model_.parts[0];
    Stage& s = st();
    const uint32_t n = uint32_t(P.check_words.size());
    if (n == 0 || P.check_idx.size() != n || P.check_off.size() != n || !P.expert_table)
      throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine: the table form but no load-check samples");
    const auto got = read_expert_samples(s.ctx, s.imm, P);
    for (uint32_t g = 0; g < n; ++g)
      if (got[g] != P.check_words[g]) {
        const uint32_t slot = P.check_idx[g] % (2 * d.experts), l = P.check_idx[g] / (2 * d.experts);
        const uint32_t e = slot % d.experts;
        throw std::runtime_error(
            "runtime::qwen4exp::Qwen4ExpEngine: the card reads layer " + std::to_string(l) +
            "'s expert " + std::to_string(e) + " (" + (slot < d.experts ? "gate||up" : "down") + " block, " +
            (model_.tier.resident(l, e) ? "in VRAM" : "in pinned host memory") + ") at byte " +
            std::to_string(P.check_off[g]) + " as a different word than the checkpoint's - the expert upload or its "
            "table address is wrong (or a pinned page is aliased or unmapped). Load again; if it repeats, report it "
            "with this line");
      }
    expert_words_checked_ += n;
  }
  model_.expert_check_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool Qwen4ExpEngine::settle() {
  if (!q().pending) return true;
  if (st().fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) q().pending = false;
  return !q().pending;
}

l0::Context& Qwen4ExpEngine::stage_ctx() const { return st().ctx; }
Qwen4ExpBuffers& Qwen4ExpEngine::stage_buffers() const { return st().buffers; }
Control* Qwen4ExpEngine::stage_control() const { return st().ctl; }
l0::CmdList& Qwen4ExpEngine::stage_imm() const { return st().imm; }
const Qwen4ExpBuffers& Qwen4ExpEngine::seq_buffers(const Seq& r) const { return r.st->buffers; }

void Qwen4ExpEngine::reset_to_load() {
  reset();
  while (give_back_pages()) {   // the pool's segments back to the expert cache, as far as no request holds their pages
  }
  settle_experts();   // their experts' copies landed, the rows at them
  if (pf_unlend_) pf_unlend_();
  if (q().cpu) q().cpu->restore_startup();
}

void Qwen4ExpEngine::settle_experts() {
  if (!pf_lend_) return;
  const std::unique_lock alone(run_mu_);   // the table rows change: no step of any request runs then
  pf_lend_(true, true);
}

void Qwen4ExpEngine::reset() {
  draft_end();
  claim();
  reset_request();
  lend_idle();
}

void Qwen4ExpEngine::reset_request() {
  const std::shared_lock running(run_mu_);   // not under another request's prefill
  // a running prefill list is waited for first (pf_settle_ is set by prepare_prefill; b70_qwen4exp_prefill's) - the
  // buffers below are not touched under a running list.
  if (pf_settle_ && !pf_settle_())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::reset: a prefill list is still running after " +
                             std::to_string(opt_.prefill_timeout_ms) + " ms");
  if (!settle())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::reset: the last step is still running after " +
                             std::to_string(opt_.timeout_ms) + " ms");
  st().buffers.zero(st().imm, q().kv_end);
  std::memset(st().ctl, 0, sizeof(Control));   // the device's was zeroed with the buffers
  st().ctl->rope_shift = q().media ? q().media->shift : 0;   // the request's images outlive a reset
  if (q().cpu) q().cpu->reset();
  forget_head();
  if (q().mtp) q().mtp->zero(st().imm, q().kv_end);   // Control, KV, keys, tail, R rows
  if (pool_) {   // its pages back, each zeroed below the positions it wrote (before another request can take it)
    const std::lock_guard lock(pool_mu_);
    const uint32_t held = uint32_t(pool_->pages_of(q().index).size()) * kKvPage;
    for (const KvPool::Zero& z : pool_->release(q().index, std::min(q().kv_end, held)))
      kv_pool_->zero_rows(st().imm, z.page, z.rows);
  }
  q().kv_end = 0;
  q().df_pending = nullptr;
  st().commit_pending = false;   // its ring writes are the zeroed state's
  if (drafter_) {   // a cold drafter (the request's session)
    const auto df = df_use();
    drop_rows_commits();
    drafter_->reset(st().imm);
  }
  q().verify_k = kNoVerify;
  q().rows_at = kNoRows;
  q().draft_ids.clear();
  q().broken = false;
}

void Qwen4ExpEngine::fail(const std::string& what) {
  q().broken = true;
  throw std::runtime_error("prefill: " + what + ". The session's state is not valid; reset() before the next step");
}

CapturedStep& Qwen4ExpEngine::active() const { return injected_ ? *st().inj_step : *st().step; }

void Qwen4ExpEngine::step_once() {
  common::round_verify();
  const bool cpu = q().cpu && !injected_;
  submit(active(), false, cpu ? q().cpu.get() : nullptr, 1,
         cpu && st().step_cpu ? &*st().step_cpu : nullptr);
}

void Qwen4ExpEngine::submit(CapturedStep& list, bool wide, CpuExperts* cpu, uint32_t cpu_m, CapturedStep* cpu_list) {
  if (q().lent) throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine: a step of a request whose buffers are lent");
  q().rows_at = kNoRows;   // its logits are its own buffers' again
  draft_end();
  if (q().broken) throw std::runtime_error("prefill: a chunk failed earlier in this session; reset() first");
  Stage& pl = st();
  // what can refuse the step, before its PLE reads start (a refused step leaves none in flight)
  const size_t pos = pl.ctl->pos, n = pl.ctl->n_active;
  if (pos + n > size_t(max_len_))
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: pos " + std::to_string(pos) + " + n_active " +
                             std::to_string(n) + " exceeds max_len " + std::to_string(max_len_) +
                             " - the KV, the indexer keys and the RoPE table stop there");
  need_pages(uint32_t(pos + n), "a step");   // its rows' K / V and keys (a rejected row's too: rewritten before read)
  // Reset any Chrome trace timestamp events before starting SSD reads or waking CPU experts.
  Stage::TraceList* prof_main = nullptr;
  Stage::TraceList* prof_cpu = nullptr;
  bool prof_main_ok = false, prof_cpu_ok = false;
  if (pl.trace_anchor) {
    prof_main = pl.trace_prof_for(list.list.handle());
    prof_cpu = cpu_list ? pl.trace_prof_for(cpu_list->list.handle()) : nullptr;
    prof_main_ok = pl.reset_trace_prof(prof_main);
    prof_cpu_ok = prof_cpu && prof_cpu != prof_main ? pl.reset_trace_prof(prof_cpu) : prof_main_ok;
  }
  // --n-gram-location ssd: the step's reads start here; right after the lists' submit the host waits for them and releases
  // the lists' wait before the gather (also when a read failed: the step drains, then the error is thrown)
  std::exception_ptr ple_err;
  if (q().ple) {
    q().ple_ready->host_reset();
    q().ple->begin(pl.ctl->pos, wide ? pl.ctl->wide_cur : pl.ctl->cur_token, pl.ctl->n_active);
  }
  const auto ple_release = [&] {
    if (!q().ple) return;
    common::round_rows();
    try {
      q().ple->finish();
    } catch (...) {
      ple_err = std::current_exception();
    }
    q().ple_ready->host_signal();
  };
  const struct Checked {   // check_ple_ids: after the step, the card's ids against the host's
    Qwen4ExpEngine& e;
    Stage& s;
    uint32_t n;
    ~Checked() {
      if (!e.ple_check_ || !e.q().ple || std::uncaught_exceptions()) return;
      std::vector<uint64_t> got(size_t(n) * Q4PleStage::kHeads);
      s.imm.copy(got.data(), s.buffers.ple_ids.ptr(), got.size() * 8);
      ++e.ple_checked_;
      if (std::memcmp(got.data(), e.q().ple->staged_ids(0), got.size() * 8) != 0) ++e.ple_mismatched_;
    }
  } checked{*this, pl, pl.ctl->n_active};
  // the table rows may change: no step of any request runs then
  if (pf_lend_ && pf_lend_(false, false)) {
    const std::unique_lock alone(run_mu_);
    pf_lend_(true, false);
  }
  const std::shared_lock running(run_mu_);
  if (cpu) cpu->before_step(cpu_m);
  const bool use_cpu_list = cpu && cpu_list && cpu->on(cpu_m);
  CapturedStep& run_list = use_cpu_list ? *cpu_list : list;
  // the list, after a deferred commit's list in the same submission
  Stage& s = st();
  Stage::TraceList* active_prof = use_cpu_list ? (prof_cpu_ok ? prof_cpu : nullptr)
                                               : (prof_main_ok ? prof_main : nullptr);
  const bool commit = std::exchange(s.commit_pending, false);
  ze_command_list_handle_t h[2] = {commit ? s.wide_commit->list.handle() : nullptr, run_list.list.handle()};
  {
    char sargs[64];
    if (common::chrome_trace::enabled()) {
      std::snprintf(sargs, sizeof(sargs), "\"pos\":%zu,\"n\":%zu,\"cpu_m\":%u", pos, n, cpu_m);
    }
    common::chrome_trace::ScopedSpan ssp(common::chrome_trace::kPidCpu, common::chrome_trace::current_main_tid(),
                                         "step", "q4_submit_wait", common::chrome_trace::enabled() ? sargs : "");
    s.queue.execute(commit ? 2 : 1, commit ? h : h + 1, &s.fence);
    ple_release();
    s.fence.wait();
  }
  if (active_prof) s.emit_trace_prof(active_prof, n > 1 ? "q4_verify" : "q4_decode");
  if (ple_err) {
    q().broken = true;
    std::rethrow_exception(ple_err);
  }
  s.trace_routes(model_.parts[0], model_.desc, uint32_t(n));
  if (pf_decode_route_) pf_decode_route_(s.imm, s.buffers, uint32_t(n), 0u);
}

void Qwen4ExpEngine::set_token(uint32_t id) {
  if (id >= model_.desc.vocab)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: id " + std::to_string(id) +
                             " is outside the vocabulary (" + std::to_string(model_.desc.vocab) + ")");
  st().ctl->cur_token[0] = id;
}

void Qwen4ExpEngine::set_media(std::shared_ptr<const PromptMedia> m) {
  if (!m && !kernels::qwen4exp::shapes(model_.desc).mrope) return;
  if (!kernels::qwen4exp::shapes(model_.desc).mrope)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine::set_media: " + model_.desc.name +
                           " was loaded without a vision tower (Qwen4ExpDesc::mrope): its binaries take no images");
  claim();
  if (m) check_media(*m, model_.desc.hidden);
  if (!settle())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::set_media: the last step is still running after " +
                             std::to_string(opt_.timeout_ms) + " ms");
  q().media = std::move(m);
  st().ctl->rope_shift = q().media ? q().media->shift : 0;
}

void Qwen4ExpEngine::ingest(const std::vector<uint32_t>& ids) {
  claim();
  // a step ropes its token at pos + shift and takes the table's row: a request's image tokens go through prefill()
  if (!media_decodable(q().media.get(), pos(), pos() + uint32_t(ids.size()), model_.desc.hidden))
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine::ingest: this request's image tokens go through prefill()");
  for (uint32_t id : ids) {
    st().ctl->n_active = 1;
    set_token(id);
    if (spec_on())
      mtp_step1();
    else
      step_once();
  }
}

std::vector<uint32_t> Qwen4ExpEngine::generate(uint32_t n, std::optional<std::function_ref<void(uint32_t)>> on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  st().ctl->n_active = 1;
  double fence_ms = 0.0;
  const Clock::time_point t0 = Clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t id = st().ctl->cur_token[0];
    const Clock::time_point f0 = Clock::now();
    if (spec_on())
      mtp_step1();
    else
      step_once();
    fence_ms += ms_since(f0);
    out.push_back(id);
    if (on_token) (*on_token)(id);
  }
  last_gen_ms_ = ms_since(t0);
  last_fence_ms_ = fence_ms;
  last_tok_per_s_ = (n != 0 && last_gen_ms_ > 0.0) ? double(n) * 1000.0 / last_gen_ms_ : 0.0;
  return out;
}

uint32_t Qwen4ExpEngine::pending() const { return st().ctl->cur_token[0]; }
uint32_t Qwen4ExpEngine::pos() const { return st().ctl->pos; }
Control Qwen4ExpEngine::control() const { return *st().ctl; }

// --- the injected run ------------------------------------------------------------------------------------------
void Qwen4ExpEngine::build_injected() {
  if (st().inj_step) return;
  if (!inj_rows_) {
    inj_rows_ = std::make_unique<l0::Mem>(st().ctx, l0::MemKind::Host, injected_bytes(model_.desc));
    std::memset(inj_rows_->ptr(), 0, inj_rows_->size());
  }
  st().inj_step.emplace(build(st().ctx, model_, model_.parts[0], st().buffers, tap_.get(), inj_rows_.get()));
}
void Qwen4ExpEngine::set_injected_selection(bool on) {
  if (on && spec_on())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the injected selection is a decode-list debug run; with "
                             "the MTP head or the drafter every step runs the verify lists - load without either");
  if (on) build_injected();
  injected_ = on;
}
uint32_t* Qwen4ExpEngine::injected_list(uint32_t qsa_index) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (qsa_index >= d.qsa_before(d.layers))
    throw std::out_of_range("injected_list: QSA layer " + std::to_string(qsa_index) + " of " +
                            std::to_string(d.qsa_before(d.layers)));
  build_injected();
  return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(inj_rows_->ptr()) + list_at(qsa_index));
}
size_t Qwen4ExpEngine::injected_launches() const {
  return decode_launches(model_.desc, model_.placement, true);
}

size_t Qwen4ExpEngine::launches() const {
  if (!injected_ && q().cpu && st().step_cpu && q().cpu->on(1)) return st().step_cpu->kernel_count;
  return active().kernel_count;
}
const CapturedStep& Qwen4ExpEngine::step() const { return *st().step; }

std::vector<double> Qwen4ExpEngine::profile_decode(uint32_t replays) {
  if (q().mtp) throw std::runtime_error("profile_decode: no MTP head");
  ProfileEvents prof(st().ctx);
  std::unique_ptr<l0::GpuClockAnchor> anchor;
  if (common::chrome_trace::enabled()) anchor = std::make_unique<l0::GpuClockAnchor>(st().ctx);
  ListSpec spec;
  spec.prof = &prof;
  CapturedStep p = build(st().ctx, model_, model_.parts[0], st().buffers, tap_.get(), nullptr, spec);
  std::vector<double> us(p.kernel_count, 0.0);
  for (uint32_t r = 0; r < replays; ++r) {
    for (l0::Event& e : prof.events) e.reset();
    submit(p);
    for (size_t i = 0; i < us.size(); ++i) {
      us[i] += prof.events[i].duration_us() / replays;
      if (anchor && anchor->valid()) {
        const auto [s_raw, e_raw] = prof.events[i].raw_timestamps();
        const double s_us = anchor->to_host_us(s_raw);
        const double d_us = anchor->duration_us(s_raw, e_raw);
        common::chrome_trace::complete(common::chrome_trace::kPidGpu, common::chrome_trace::kTidGpuCompute, "q4_decode",
                                       p.labels[i], s_us, d_us);
      }
    }
  }
  return us;
}

// --- read-backs ----------------------------------------------------------------------------------------------------
std::vector<uint16_t> Qwen4ExpEngine::read_debug_H() {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (!tap_) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: constructed without debug_tap");
  std::vector<uint16_t> v(size_t(d.layers) * d.hc_n());
  st().imm.copy(v.data(), tap_->ptr(), v.size() * 2);
  return v;
}

std::vector<uint16_t> Qwen4ExpEngine::read_debug_dflash() {
  const model::Qwen4ExpDesc& d = model_.desc;
  const auto& layers = model::kQwen4MoeDflashTaps;
  std::vector<uint16_t> v(layers.size() * d.hidden);
  for (size_t t = 0; t < layers.size(); ++t)
    if (layers[t] + 1 < d.layers)
      st().imm.copy(v.data() + t * d.hidden, tap_->as<uint8_t>() + tap_dflash_at(d) + t * d.hidden * 2, d.hidden * 2);
  return v;
}

std::vector<float> Qwen4ExpEngine::read_debug_router() {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (!tap_ || d.dense())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: no router tap (needs debug_tap and a MoE model)");
  std::vector<float> v(size_t(d.layers) * d.router_n());
  st().imm.copy(v.data(), tap_->as<uint8_t>() + tap_router_at(d), v.size() * 4);
  return v;
}

std::vector<uint32_t> Qwen4ExpEngine::read_routes() {
  const model::Qwen4ExpDesc& d = model_.desc;
  std::vector<uint32_t> v(size_t(d.layers) * kRouteWords);
  for (uint32_t l = 0; l < d.layers; ++l) {   // row 0 of each layer's rows (the scratch's stride: 1, or 4 with the head)
    Stage& s = st();
    s.imm.copy(v.data() + size_t(l) * kRouteWords,
               static_cast<const uint8_t*>(s.buffers.routes.ptr()) + s.buffers.route_off(l), size_t(kRouteWords) * 4);
  }
  return v;
}

uint32_t Qwen4ExpEngine::read_step_misses() {
  const std::vector<uint32_t> routes = read_routes();
  return step_misses(st().imm, model_.parts[0], model_.desc, routes);
}

std::vector<uint32_t> Qwen4ExpEngine::read_selection(uint32_t layer) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer)) throw std::out_of_range("read_selection: layer " + std::to_string(layer) + " is not a QSA layer");
  const uint32_t qi = d.qsa_before(layer);
  std::vector<uint32_t> row(kListRow);
  if (injected_)
    std::memcpy(row.data(), static_cast<const uint8_t*>(inj_rows_->ptr()) + list_at(qi), size_t(kListRow) * 4);
  else
    st().imm.copy(row.data(), static_cast<const uint8_t*>(st().buffers.list.ptr()) + st().buffers.list_off(qi),
                     size_t(kListRow) * 4);
  const uint32_t c = std::min(row[kCountWord], kListMax);
  std::vector<uint32_t> out(row.begin(), row.begin() + c);
  out.push_back(row[kCountWord]);
  return out;
}

std::vector<float> Qwen4ExpEngine::read_selection_diag() {
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t nq = d.qsa_before(d.layers);
  std::vector<float> v(size_t(nq) * 2, 0.0f);
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (!d.is_qsa(l)) continue;
    const uint32_t qi = d.qsa_before(l);
    st().imm.copy(v.data() + size_t(qi) * 2,
                     static_cast<const uint8_t*>(st().buffers.diag.ptr()) + st().buffers.diag_off(qi), 8);
  }
  return v;
}

std::vector<float> Qwen4ExpEngine::read_last_qsa_scores() {
  const model::Qwen4ExpDesc& d = model_.desc;
  uint32_t last = d.layers;
  for (uint32_t l = 0; l < d.layers; ++l)
    if (d.is_qsa(l)) last = l;
  if (last == d.layers) throw std::out_of_range("read_last_qsa_scores: no QSA layer is loaded");
  std::vector<float> v(max_len_ / d.idx_compress);
  st().imm.copy(v.data(), st().buffers.scores.ptr(),
                                                v.size() * 4);
  return v;
}

std::vector<uint64_t> Qwen4ExpEngine::read_ple_ids() {
  Stage& s = st();
  std::vector<uint64_t> v(model_.desc.ple_heads);
  s.imm.copy(v.data(), s.buffers.ple_ids.ptr(), v.size() * 8);
  return v;
}

std::vector<float> Qwen4ExpEngine::read_logits() {
  Stage& s = st();
  std::vector<float> v(model_.desc.vocab);
  s.imm.copy(v.data(), s.buffers.logits.ptr(), v.size() * 4);
  return v;
}
void Qwen4ExpEngine::read_logits_into(float* host) {
  Stage& s = st();
  s.imm.copy(host, s.buffers.logits.ptr(), size_t(model_.desc.vocab) * 4);
}

std::vector<uint16_t> Qwen4ExpEngine::read_kv(uint32_t layer, uint32_t first, uint32_t count, bool v) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer)) throw std::out_of_range("read_kv: layer " + std::to_string(layer));
  if (size_t(first) + count > max_len_) throw std::out_of_range("read_kv: past max_len");
  Stage& s = st();
  std::vector<uint16_t> out(size_t(count) * kv_row_bytes(d) / 2);
  read_positions(v ? s.buffers.v_layer(layer) : s.buffers.k_layer(layer), kv_row_bytes(d), kKvPage, first, count,
                 out.data());
  return out;
}

std::vector<uint8_t> Qwen4ExpEngine::read_layer_state(uint32_t layer) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers) throw std::out_of_range("read_layer_state: layer " + std::to_string(layer));
  flush_gdn();   // the committed GDN state
  Stage& s = st();
  const Qwen4ExpBuffers& b = s.buffers;
  std::vector<uint8_t> out;
  const auto append = [&](const void* p, size_t n) {
    const size_t at0 = out.size();
    out.resize(at0 + n);
    s.imm.copy(out.data() + at0, p, n);
  };
  // a per-position allocation's max_len elements (several requests: through the request's table)
  const auto positions = [&](const void* base, size_t bytes, uint32_t unit, uint32_t count) {
    const size_t at0 = out.size();
    out.resize(at0 + count * bytes);
    read_positions(base, bytes, unit, 0, count, out.data() + at0);
  };
  if (d.is_qsa(layer)) {
    positions(b.k_layer(layer), kv_row_bytes(d), kKvPage, max_len_);   // K then V
    positions(b.v_layer(layer), kv_row_bytes(d), kKvPage, max_len_);
    if (d.kv8) {   // their scales
      positions(b.k_scale_layer(layer), kv_scale_row_bytes(d), kKvPage, max_len_);
      positions(b.v_scale_layer(layer), kv_scale_row_bytes(d), kKvPage, max_len_);
    }
    positions(b.idx_keys_layer(layer), idx_key_slot_bytes(d), kKvPage / d.idx_compress, max_len_ / d.idx_compress);
    append(b.tail_layer(layer), size_t(kIdxTail) * d.idx_dim * 2);
  } else {
    append(b.gdn_state_layer(layer), gdn_state_bytes_per_layer(d));
    append(b.conv_ring_layer(layer), conv_ring_bytes_per_layer(d));
  }
  if (layer == d.ple_layer) append(b.ple.ptr(), ple_state_bytes(d));
  return out;
}

MemoryComponents Qwen4ExpEngine::memory_use() const {
  // every allocation of the engine is in a paired buffers struct or says why not.
  static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpEngine>().empty(), gs::buffers_problem<l0::Mem, Qwen4ExpEngine>());
  const loader::Q4DevicePart& P = model_.parts.at(0);
  MemoryComponents c;
  c.model = P.bytes + P.rope_bytes;
  c.decode_state = tap_ ? tap_->size() : 0;
  // every request's buffers and head
  for (const std::unique_ptr<Seq>& r : seqs_) {
    const Qwen4ExpBuffers& b = r->st->buffers;
    c.kv += b.bytes(gs::Group::Kv);
    c.decode_state += b.bytes(gs::Group::State) + b.bytes(gs::Group::Scratch);
    if (r->mtp) {   // the head's KV and keys in kv, the rest in decode state (plan())
      c.kv += r->mtp->bytes(gs::Group::Kv);
      c.decode_state += r->mtp->bytes(gs::Group::State) + r->mtp->bytes(gs::Group::Scratch);
    }
  }
  if (kv_pool_) {   // several requests: the KV page pool, once (its page table in decode state)
    c.kv += kv_pool_->bytes(gs::Group::Kv);
    c.decode_state += kv_pool_->bytes(gs::Group::State);
  }
  // the verify over several requests (build_rows): its shared rows, a stage a row group and the 32-row list's
  for (const RowSet* g : {&groups_[0], &groups_[1], &all_})
    if (const Stage* r = g->st.get()) {
      c.kv += r->buffers.bytes(gs::Group::Kv);
      c.decode_state += r->buffers.bytes(gs::Group::State) + r->buffers.bytes(gs::Group::Scratch);
    }
  if (drafter_) c.drafter = drafter_->bytes() + df_staging_->size();
  c.prefill_scratch = pf_bytes_;   // after prepare_prefill
  return c;
}

// --- prefix-cache snapshots ------------------------------------------------------------------------------
void Qwen4ExpEngine::settle_all(const char* what) {
  flush_commit();
  if (pf_settle_ && !pf_shadow_ && !pf_settle_())
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what + ": a prefill list is still "
                             "running after " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  if (!settle())
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what + ": the last step is still "
                             "running after " + std::to_string(opt_.timeout_ms) + " ms");
}

uint8_t* Qwen4ExpEngine::snap_ptr(const SnapRun& r) const {
  // GdnState is gdn_state, always (the rows a commit left are replayed into it first - save_state flushes);
  // MtpHidden is hh (row 0: R_{pos-1}).
  const l0::Mem* m = kv_pool_ ? kv_pool_->snap_mem(r.tensor) : nullptr;   // several requests: the pool's KV
  if (!m) m = snap_mem(st().buffers, q().mtp.get(), r.tensor);
  contract_assert(m != nullptr);                       // the head's runs: with it
  contract_assert(r.offset + r.bytes <= m->size());   // a snapshot run within its allocation
  return static_cast<uint8_t*>(m->ptr()) + r.offset;
}

size_t Qwen4ExpEngine::state_bytes() const {
  return state_snapshot_bytes(model_.desc, mtp()) + (drafter_ ? drafter_->ring_bytes() : 0);   // the ring last
}
size_t Qwen4ExpEngine::kv_bytes(uint32_t n_pos) const { return kv_snapshot_bytes(model_.desc, 0, n_pos, mtp()); }

void Qwen4ExpEngine::snap_view(bool on) {
  if (on && q().snap_count == 0)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine::snap_view: the last pass took no snapshot inside a run");
  q().snap_view_idx = on ? (q().snap_count - 1) : UINT32_MAX;
}

void Qwen4ExpEngine::snap_view_at(uint32_t at) {
  if (at == 0) {
    q().snap_view_idx = UINT32_MAX;
    return;
  }
  for (uint32_t i = 0; i < q().snap_count; ++i)
    if (q().snap_at[i] == at) {
      q().snap_view_idx = i;
      return;
    }
  throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine::snap_view_at: no snapshot at " + std::to_string(at));
}

uint32_t Qwen4ExpEngine::df_staging_cap() const {
  if (!drafter_ || !df_staging_) return 0;
  const size_t tap_row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
  if (tap_row == 0) return 0;
  const size_t rows = df_staging_->size() / tap_row;
  return rows > 256 ? uint32_t(rows - 256) : 0u;
}

uint32_t Qwen4ExpEngine::df_window() const { return drafter_ ? uint32_t(drafter_->window()) : 0u; }
l0::CmdList& Qwen4ExpEngine::snap_copy() {
  if (!q().snap_copy) q().snap_copy = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(st().ctx));
  return *q().snap_copy;
}

l0::CmdList& Qwen4ExpEngine::snap_rows() {
  if (!q().snap_rows) q().snap_rows = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(st().ctx));
  return *q().snap_rows;
}

void Qwen4ExpEngine::snap_beside_wait() {
  for (const std::unique_ptr<Seq>& s : seqs_) {
    if (s->snap_copy) s->snap_copy->host_synchronize();
    if (s->snap_rows) s->snap_rows->host_synchronize();
  }
  image_saving_ = false;
}

void Qwen4ExpEngine::snap_state_wait() {
  if (mtp()) return snap_beside_wait();   // the next call rewrites the head's last K/V row
  for (const std::unique_ptr<Seq>& s : seqs_)
    if (s->snap_copy) s->snap_copy->host_synchronize();
}

bool Qwen4ExpEngine::snap_beside_done() {
  return std::ranges::all_of(seqs_, [](const std::unique_ptr<Seq>& s) {
    return (!s->snap_copy || s->snap_copy->host_synchronize(0)) && (!s->snap_rows || s->snap_rows->host_synchronize(0));
  });
}

void Qwen4ExpEngine::save_state(void* host) {
  const std::shared_lock running = snap_lock();   // not under another request's prefill
  draft_end();
  settle_all("save_state");
  if (q().verify_k != kNoVerify)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine::save_state: a verify is pending its commit");
  auto* h = static_cast<uint8_t*>(host);
  const uint32_t eos = model_.desc.ple_eos;
  // a hook beside the prefill's next chunks, or a pass's point inside a run (snap_view): the image copied there
  const bool sv = q().snap_view_idx != UINT32_MAX;
  const uint8_t* const shadow = pf_shadow_ ? pf_shadow_ : sv ? q().snap_sh[q().snap_view_idx]->as<uint8_t>() : nullptr;
  if (shadow) {
    const uint32_t at = pf_shadow_ ? pos() : q().snap_at[q().snap_view_idx];
    const uint8_t* sh = shadow;
    for (const SnapRun& r : state_runs(model_.desc, model_.placement, at, mtp())) {
      if (r.pad || r.zero) {
        std::memset(h, 0, r.bytes);
        if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);
      } else if (snap_beside_) {
        snap_rows().copy(h, sh, r.bytes);
      }
      h += r.bytes;
      sh += r.bytes;
    }
    if (snap_beside_) {
      if (drafter_) snap_rows().copy(h, sh, drafter_->ring_bytes());
      image_saving_ = true;
      return;
    }
    // the image's copied runs on kShadowThreads threads, each its share of every run: a one-card pass waits
    // for its mid-prompt snapshot's hook before its head
    constexpr uint32_t kShadowThreads = 8;
    std::array<std::thread, kShadowThreads - 1> t;
    const auto share = [&](uint32_t i) {
      auto* hh = static_cast<uint8_t*>(host);
      const uint8_t* s0 = shadow;
      for (const SnapRun& r : state_runs(model_.desc, model_.placement, at, mtp())) {
        if (!r.pad && !r.zero) {
          const size_t a = r.bytes * i / kShadowThreads, b = r.bytes * (i + 1) / kShadowThreads;
          std::memcpy(hh + a, s0 + a, b - a);
        }
        hh += r.bytes;
        s0 += r.bytes;
      }
    };
    for (uint32_t i = 1; i < kShadowThreads; ++i) t[i - 1] = std::thread(share, i);
    share(0);
    for (std::thread& x : t) x.join();
    if (drafter_) std::memcpy(h, sh, drafter_->ring_bytes());
    return;
  }
  flush_gdn();
  for (const SnapRun& r : state_runs(model_.desc, model_.placement, pos(), mtp())) {
    if (r.pad || r.zero) {
      std::memset(h, 0, r.bytes);   // positions before 0 / filler: a cold run's history
      if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);   // q4_ple_gather reads EOS there
    } else {
      snap_copy().copy(h, snap_ptr(r), r.bytes);
    }
    h += r.bytes;
  }
  if (drafter_) {
    const auto df = df_use();
    flush_projection();
    drafter_->save_ring(snap_copy(), h);
  }
  if (!snap_beside_) snap_copy().host_synchronize();
}

void Qwen4ExpEngine::load_state(const void* host, uint32_t p) {
  draft_end();
  if (q().broken) reset();   // a failed prefill: the restore below rewrites what the session reads
  forget_head();
  claim();
  q().rows_at = kNoRows;
  const std::shared_lock running = snap_lock();   // not under another request's prefill
  settle_all("load_state");
  // The GDN state goes into gdn_state with no committed rows over it.
  st().ctl->gdn_pend = 0;
  q().verify_k = kNoVerify;
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : state_runs(model_.desc, model_.placement, p, mtp())) {
    if (!r.pad) snap_copy().copy(snap_ptr(r), h, r.bytes);
    h += r.bytes;
  }
  q().df_pending = nullptr;   // the ring below replaces what it would have written
  if (drafter_) {
    const auto df = df_use();
    drop_rows_commits();
    drafter_->load_ring(snap_copy(), h);
  }
  snap_copy().host_synchronize();
  st().ctl->pos = p;
  st().ctl->n_active = 0;
  if (q().ple) {   // the history the restored ring holds
    Stage& pl = st();
    uint32_t ring[Q4PleStage::kRing];
    pl.imm.copy(ring, pl.buffers.ple_ids_ring(), sizeof(ring));
    q().ple->set_ring(ring);
  }
}

void Qwen4ExpEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  const std::shared_lock running = snap_lock();   // not under another request's prefill
  settle_all("save_kv");
  auto* h = static_cast<uint8_t*>(host);
  for (const SnapRun& r : kv_runs_of(begin, end)) {
    if (pf_kv_)   // inside a hook beside the prefill: on the read ahead's list, waited for by the prefill
      ZE_CHECK(zeCommandListAppendMemoryCopy(pf_kv_, h, snap_ptr(r), r.bytes, nullptr, 0, nullptr));
    else
      snap_rows().copy(h, snap_ptr(r), r.bytes);
    h += r.bytes;
  }
  if (!pf_kv_ && !snap_beside_) snap_rows().host_synchronize();
}

std::vector<Qwen4ExpEngine::ShadowCopy> Qwen4ExpEngine::shadow_copies(uint32_t pos) const {
  const model::Qwen4ExpDesc& d = model_.desc;
  const model::Q4Placement& p = model_.placement;
  std::vector<uint32_t> gdn, qsa;   // the g-th GDN / QSA layer
  for (uint32_t l = 0; l < d.layers; ++l) (d.is_qsa(l) ? qsa : gdn).push_back(l);
  const size_t tail = size_t(kIdxTail) * d.idx_dim * 2;   // a QSA layer's open-block slots
  std::vector<ShadowCopy> out;
  size_t off = 0;
  for (const SnapRun& r : state_runs(d, p, pos, mtp())) {
    if (!r.pad && !r.zero) {
      uint32_t layer = d.layers;   // the head's pass: its open block, R_{pos - 1}
      switch (r.tensor) {
        case SnapTensor::GdnState: layer = gdn[r.offset / gdn_state_bytes_per_layer(d)]; break;
        case SnapTensor::ConvRing: layer = gdn[r.offset / conv_ring_bytes_per_layer(d)]; break;
        case SnapTensor::PleIds:
        case SnapTensor::PleRing: layer = d.ple_layer; break;
        case SnapTensor::IdxTail: layer = qsa[r.offset / tail]; break;
        default: break;
      }
      out.push_back({layer, r.tensor == SnapTensor::PleIds || r.tensor == SnapTensor::PleRing, snap_ptr(r), off,
                     r.bytes});
    }
    off += r.bytes;
  }
  return out;
}

void Qwen4ExpEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  claim();
  const std::shared_lock running = snap_lock();   // not under another request's prefill
  settle_all("load_kv");
  need_pages(end, "load_kv");
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : kv_runs_of(begin, end)) {
    st().imm.copy(snap_ptr(r), h, r.bytes);
    h += r.bytes;
  }
}

// --- the KV page pool (several requests) ---------------------------------------------------------------------
uint32_t Qwen4ExpEngine::pages_free() const {
  const std::lock_guard lock(pool_mu_);
  return pool_ ? pool_->pages_free() : 0;
}
uint32_t Qwen4ExpEngine::pages_held(uint32_t seq) const {
  const std::lock_guard lock(pool_mu_);
  return pool_ ? uint32_t(pool_->pages_of(seq).size()) : 0;
}
std::vector<uint32_t> Qwen4ExpEngine::pool_pages_of(uint32_t seq) const {
  const std::lock_guard lock(pool_mu_);
  return pool_ ? pool_->pages_of(seq) : std::vector<uint32_t>{};
}
std::vector<uint32_t> Qwen4ExpEngine::read_page_table(uint32_t seq) {
  std::vector<uint32_t> t(pages_held(seq));
  if (!t.empty()) st().imm.copy(t.data(), kv_pool_->table(seq), t.size() * 4);
  return t;
}

void Qwen4ExpEngine::need_pages(uint32_t upto, const char* what) {
  if (take_pages(upto)) return;
  const std::lock_guard lock(pool_mu_);
  throw std::runtime_error(std::format("runtime::qwen4exp::Qwen4ExpEngine: {} up to position {:d} needs {:d} more KV pages, "
                                       "the pool has {:d} free of {:d}", what, upto,
                                       kv_pages(upto) - uint32_t(pool_->pages_of(q().index).size()),
                                       pool_->pages_free(), pool_->pages_total()));
}

void Qwen4ExpEngine::keep_pages(uint32_t upto) {
  if (!pool_) return;
  draft_end();
  const std::shared_lock running(run_mu_);   // not under another request's prefill
  settle_all("keep_pages");
  const std::lock_guard lock(pool_mu_);
  const uint32_t held = uint32_t(pool_->pages_of(q().index).size()), keep = kv_pages(upto);
  if (keep >= held) return;
  for (const KvPool::Zero& z : pool_->release(q().index, std::min(q().kv_end, held * kKvPage), keep))
    kv_pool_->zero_rows(st().imm, z.page, z.rows);
  q().kv_end = std::min(q().kv_end, keep * kKvPage);
}

bool Qwen4ExpEngine::take_pages(uint32_t upto) {
  Seq& r = q();
  if (!pool_) {   // one request: what reset zeroes
    r.kv_end = std::max(r.kv_end, upto);
    return true;
  }
  const std::lock_guard lock(pool_mu_);
  const std::vector<uint32_t>& t = pool_->pages_of(r.index);
  const size_t had = t.size();
  if (!pool_->take(r.index, upto)) return false;
  if (t.size() > had)   // the new entries
    st().imm.copy(kv_pool_->table(r.index) + had, t.data() + had, (t.size() - had) * 4);
  r.kv_end = std::max(r.kv_end, upto);
  return true;
}

uint32_t Qwen4ExpEngine::pages_borrowed() const {
  const std::lock_guard lock(pool_mu_);
  return pool_ ? pool_->pages_total() - pool_->pages_base() : 0;
}
uint32_t Qwen4ExpEngine::pool_ceiling() const {
  return kv_pool_ && kv_pool_->elastic ? kv_pool_->elastic->ceiling() : kv_pool_pages();
}
uint32_t Qwen4ExpEngine::pages_in_last(uint32_t seq) const {
  const std::lock_guard lock(pool_mu_);
  if (!pool_ || pool_->pages_total() == pool_->pages_base()) return 0;
  return pool_->held_from(seq, pool_->pages_total() - kv_pool_->elastic->seg_pages());
}

std::vector<SnapRun> Qwen4ExpEngine::kv_runs_of(uint32_t begin, uint32_t end) const {
  if (!pool_) return kv_runs(model_.desc, model_.placement, max_len_, begin, end, mtp());
  const std::lock_guard lock(pool_mu_);
  return paged_kv_runs(model_.desc, model_.placement, kv_pool_->rows, begin, end, mtp(), pool_->pages_of(q().index));
}

void Qwen4ExpEngine::read_positions(const void* base, size_t bytes, uint32_t unit, uint32_t first,
                                    uint32_t count, void* out) {
  auto* o = static_cast<uint8_t*>(out);
  const auto* b = static_cast<const uint8_t*>(base);
  if (!pool_) {
    st().imm.copy(o, b + size_t(first) * bytes, size_t(count) * bytes);
    return;
  }
  const std::vector<uint32_t> t = pool_pages_of(q().index);
  for (size_t i = first; i < size_t(first) + count;) {
    const size_t n = std::min<size_t>(first + count - i, unit - i % unit);
    if (i / unit < t.size())
      st().imm.copy(o, b + (size_t(t[i / unit]) * unit + i % unit) * bytes, n * bytes);
    else
      std::memset(o, 0, n * bytes);
    o += n * bytes;
    i += n;
  }
}

std::string Qwen4ExpEngine::memory_line() const {
  std::string s = format_memory("memory", memory_use(), st().ctx.memory_bytes());
  // The expert tier: the routed experts in VRAM and the pinned host bytes.
  const loader::Q4LoadedModel& m = model();
  if (!m.tier.all()) {
    uint32_t nv = 0;
    for (uint32_t l = 0; l < m.desc.layers; ++l) nv += m.tier.n_vram(l);
    s += std::format("\nexperts: {:d} of {:d} resident (f {:.3f}); {:.3f} GB pinned in host memory, read in place", nv,
                     m.desc.layers * m.desc.experts, double(nv) / (m.desc.layers * m.desc.experts), m.mirror_bytes / 1e9);
  }
  return s;
}

// --- the MTP head - draft / verify / commit -----------------------------------------------------
void Qwen4ExpEngine::require_mtp(const char* what) const {
  if (!q().mtp)
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what +
                             ": MTP is off - load the model with its head (loader::load_qwen4exp(..., mtp = true), "
                             "b70-serve --spec mtp)");
}
void Qwen4ExpEngine::require_spec(const char* what) const {
  if (!spec_on())
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what +
                             ": no proposer - load the model with its MTP head or build the engine with a drafter "
                             "(b70-serve --spec mtp or --spec dflash)");
}
// The head's Control keeps rope_shift 0: the head (and the DFlash drafter) propose drafts the target verifies, so they
// stay at index positions whatever the request's images (the target's own prep binaries are the _MR twins).
Control* Qwen4ExpEngine::hctl() const { return q().mtp->hctl.as<Control>(); }
const l0::Mem& Qwen4ExpEngine::control_block() const { return st().buffers.control; }

uint32_t Qwen4ExpEngine::rows_room() const {
  return pool_ ? uint32_t(std::min<uint64_t>(max_len_, (uint64_t(pages_held(q().index)) + pages_free()) * kKvPage)) : max_len_;
}

uint32_t Qwen4ExpEngine::max_verify_k() const {
  const uint32_t p = pos();
  const uint32_t room = rows_room();
  if (!spec_on() || p == 0 || p + 1 >= room) return 0;
  return std::min<uint32_t>(drafter_ ? max_draft() : kMaxDraft, room - p - 1);
}

const dflash::DFlashDraftOut& Qwen4ExpEngine::draft_tap(uint32_t k, float temperature, uint64_t seed) {
  if (!drafter_) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft_tap: no drafter (--spec dflash)");
  if (q().broken) throw std::runtime_error("prefill: a chunk failed earlier in this session; reset() first");
  if (k == 0 || k > max_verify_k())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft_tap: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(pos()));
  if (!settle()) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft_tap: a step is still running");
  draft_end();   // its lists read the drafter's host memory
  Stage& L = st();
  const auto df = df_use();
  const dflash::DFlashDraftOut& o = drafter_->draft_with(
      [this, &L](l0::CmdList& list) {   // a deferred projection first, in the same submit
        // the draft list reads pos and cur_token[0] and writes cur_token[1..k] in the device's Control: the host's
        // copy in first and back last, in the same submission (a deferred commit rides the verify list)
        l0::CmdList*& pending = q().df_pending;
        std::vector<ze_command_list_handle_t> h{L.ctl_in.handle()};
        if (pending) h.push_back(pending->handle());
        for (ze_command_list_handle_t x : take_rows_projection()) h.push_back(x);   // and the row lists' commits
        h.push_back(list.handle());
        h.push_back(L.ctl_out.handle());
        L.queue.execute(uint32_t(h.size()), h.data(), &L.fence);
        pending = nullptr;
        L.fence.wait();
      },
      k, temperature, seed);
  if (q().ple)
    q().ple->ahead(pos(), L.ctl->cur_token, 1, k);   // the verify's rows 1..k, one ticket
  return o;
}

void Qwen4ExpEngine::drafter_project(const void* staging, uint32_t pos, uint32_t n) {
  const auto df = df_use();
  flush_projection();
  const auto t0 = std::chrono::steady_clock::now();
  Stage& L = st();
  const size_t row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
  for (uint32_t r = 0; r < n; r += 8) {
    const uint32_t g = std::min<uint32_t>(8, n - r);
    L.imm.copy(drafter_->taps().ptr(), static_cast<const uint8_t*>(staging) + size_t(r) * row, size_t(g) * row);
    L.queue.execute(drafter_->projection(pos + r, g), &L.fence);
    L.fence.wait();
  }
  if (prefill::profile_enabled())   // B70_PREFILL_PROFILE: the projection after the chunks' walk, host-timed
    std::print(stderr, "drafter projection: {} rows at pos {} in {} replays of 8, {:.2f} ms\n", n, pos, (n + 7) / 8,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Qwen4ExpEngine::draft_tap_rows(const std::vector<DraftRun>& runs) {
  const std::string who = "runtime::qwen4exp::Qwen4ExpEngine::draft_tap_rows: ";
  if (!drafter_ || !rows_built()) throw std::logic_error(who + "no drafter beside the row lists (build_rows)");
  // each request's calls act on it: bound on this thread for the call (verify_rows' rule)
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  const auto use = [&](uint32_t s) {
    bound_serial_ = serial_;
    bound_seq_ = s;
  };
  const std::unique_lock df(df_mu_);
  draft_end();
  for (const DraftRun& r : runs) {
    if (r.slot >= seqs_.size()) throw std::out_of_range(who + "no request " + std::to_string(r.slot));
    use(r.slot);
    if (q().broken) throw std::runtime_error("prefill: a chunk failed earlier in this session; reset() first");
    if (r.k == 0 || r.k > max_verify_k())
      throw std::runtime_error(who + "k " + std::to_string(r.k) + " of request " + std::to_string(r.slot) +
                               " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "]");
    if (!settle()) throw std::runtime_error(who + "request " + std::to_string(r.slot) + "'s step is still running");
    flush_projection(false);   // its committed rows into its ring first (the row lists' commits ride the first pass)
  }
  const auto at = [&](uint32_t slot) {
    use(slot);
    return TapDrafter::SlotAt{pos(), max_len_, pending()};
  };
  // ridden by the first pass (none without runs): each request's deferred commit list (an 8-row run's rings; the draft
  // reads only the drafter's), then the row lists' commits into the drafter's ring
  std::vector<ze_command_list_handle_t> rows_projection;
  for (const DraftRun& r : runs) {
    use(r.slot);
    if (std::exchange(st().commit_pending, false)) rows_projection.push_back(st().wide_commit->list.handle());
  }
  if (!runs.empty())
    for (ze_command_list_handle_t x : take_rows_projection()) rows_projection.push_back(x);
  // the drafter's passes (runtime/draft_pass.h), one submission each
  std::vector<TapDrafter::DraftRun> all;
  for (const DraftRun& r : runs) all.push_back({r.slot, r.k, r.temperature, r.seed});
  for (const std::vector<TapDrafter::DraftRun>& pass : drafter_->draft_passes_of(all)) {
    // the list reads and writes each request's Control: the host's copies in first and back last, in the same
    // submission (tp's form; an immediate copy each way a request cost a host round trip each)
    drafter_->draft_rows_with(pass, at, [&](l0::CmdList& list) {
      std::vector<ze_command_list_handle_t> h = std::exchange(rows_projection, {});
      for (const TapDrafter::DraftRun& r : pass) {
        use(r.slot);
        h.push_back(st().ctl_in.handle());
      }
      h.push_back(list.handle());
      for (const TapDrafter::DraftRun& r : pass) {
        use(r.slot);
        h.push_back(st().ctl_out.handle());
      }
      Stage& G = *groups_[0].st;   // the drafter's lists run on any stage's queue of the card
      G.queue.execute(uint32_t(h.size()), h.data(), &G.fence);
      G.fence.wait();
    });
  }
  const auto together = reads_together();
  for (const DraftRun& r : runs) {
    use(r.slot);
    if (q().ple)
      q().ple->ahead(pos(), st().ctl->cur_token, 1, r.k);
  }
}

void Qwen4ExpEngine::draft(uint32_t k, std::optional<std::function_ref<uint32_t(uint32_t)>> pick,
                           std::optional<std::function_ref<bool(uint32_t, float)>> more) {
  require_mtp("draft");
  if (q().broken) throw std::runtime_error("prefill: a chunk failed earlier in this session; reset() first");
  const uint32_t p = pos();
  if (k == 0 || k > kMaxDraft || k > max_verify_k())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(p));
  Stage& L = st();
  if (!settle()) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft: a step is still running");
  need_pages(p + k, "a draft chain");   // the head's K / V and keys at p - 1 .. p + k - 2
  // The chain: step i at position p - 1 + i (the head runs one position behind); step 0's R is hh row 0 (R_{p-1})
  // and its token the pending x_p; each step's argmax advances the head Control and leaves its id in cur_token[0].
  Control* h = hctl();
  h->pos = p - 1;
  h->n_active = 1;
  h->cur_token[0] = L.ctl->cur_token[0];
  q().draft_ids.clear();
  for (uint32_t i = 0; i < k; ++i) {
    Stage::TraceList* draft_prof = L.trace_anchor ? L.trace_prof_for(L.drafts[i].list.handle()) : nullptr;
    const bool draft_prof_ok = draft_prof && L.reset_trace_prof(draft_prof);
    {
      char dargs[48];
      if (common::chrome_trace::enabled())
        std::snprintf(dargs, sizeof(dargs), "\"pos\":%u,\"draft\":%u", p - 1 + i, i);
      common::chrome_trace::ScopedSpan dsp(common::chrome_trace::kPidCpu, common::chrome_trace::current_main_tid(),
                                           "step", "q4_draft_wait", common::chrome_trace::enabled() ? dargs : "");
      L.queue.execute(L.drafts[i].list, &L.fence);
      L.fence.wait();
    }
    if (draft_prof_ok) L.emit_trace_prof(draft_prof, "q4_draft");
    uint32_t d = h->out_token[0];
    if (pick) {
      d = (*pick)(i);
      if (d >= model_.desc.vocab)
        throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft: picked id " + std::to_string(d) +
                                 " is outside the vocabulary");
      h->cur_token[0] = d;   // the next draft step's input
    }
    q().draft_ids.push_back(d);
    st().ctl->cur_token[1 + i] = d;
    if (q().ple) q().ple->ahead(p, L.ctl->cur_token, i + 1);   // the verify's row 1 + i, read while the next step runs
    if (more) {   // the head's probability at its argmax, 1 / sum exp(l - max) (draft_prob.cl)
      float norm;
      std::memcpy(&norm, &h->draft_stat[1], 4);
      if (!(*more)(i, 1.0f / norm)) break;
    }
  }
}

const uint32_t* Qwen4ExpEngine::verify_ids() const {
  require_spec("verify_ids");
  const Control* c = st().ctl;
  return q().last_verify_m == kWideRows ? c->wide_out : c->out_token;
}

void Qwen4ExpEngine::set_draft_input(uint32_t i, uint32_t id) {
  require_spec("set_draft_input");
  const uint32_t deepest = wide_ ? kWideK : eight_ ? kDfRows - 1 : kMaxDraft;
  if (i >= deepest || id >= model_.desc.vocab)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::set_draft_input: draft " + std::to_string(i) + " id " +
                             std::to_string(id));
  if (i + 1 < kDfRows) st().ctl->cur_token[1 + i] = id;
  st().ctl->wide_cur[1 + i] = id;
}

uint32_t Qwen4ExpEngine::max_wide_k() const {
  const uint32_t p = pos();
  return wide_ && p >= 1 && size_t(p) + kWideRows <= rows_room() ? kWideK : 0;
}

size_t Qwen4ExpEngine::wide_list_launches() const { return wide_ ? st().wide->kernel_count : 0; }

// A wide-form list at M rows. The 16-row list: rows x_n, d_1..d_15 from Control::wide_cur (row 0 the pending id;
// set_draft_input wrote the rest). An 8-row one (M = 5..8; verify() checked pos): rows x_n, d_1..d_{M-1} from
// cur_token (draft_tap or set_draft_input wrote them), copied to wide_cur for its PLE gather and the commit's ring.
void Qwen4ExpEngine::verify_wide(uint32_t M, CapturedStep* given) {
  const uint32_t p = pos();
  const bool sixteen = M == kWideRows;
  if (sixteen && max_wide_k() == 0)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: the 16-row list at pos " + std::to_string(p) +
                             (wide_ ? " needs pos >= 1 and pos + 16 <= max_len " + std::to_string(max_len_)
                                    : std::string(": its binaries are not built (B70_VERIFY_M8=ON)")));
  Control* c = st().ctl;
  if (sixteen)
    c->wide_cur[0] = c->cur_token[0];
  else
    std::copy(c->cur_token, c->cur_token + M, c->wide_cur);
  for (uint32_t r = 0; r < M; ++r)
    if (c->wide_cur[r] >= model_.desc.vocab)
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: id " + std::to_string(c->wide_cur[r]) +
                               " in row " + std::to_string(r) + " is outside the vocabulary");
  c->n_active = M;
  if (q().mtp) {
    Control* h = hctl();
    h->pos = p - 1;
    h->n_active = M;
    std::memcpy(h->wide_cur, c->wide_cur, sizeof(c->wide_cur));
    if (!sixteen) std::copy(c->cur_token, c->cur_token + M, h->cur_token);
  }
  q().wide_x0 = c->wide_cur[0];
  q().verify_pos = p;
  q().verify_k = M - 1;
  q().last_verify_m = M;
  q().rings = true;
  submit(given    ? *given
         : sixteen ? *st().wide
                   : st().eight[M - kVerifyRows - 1],
         true, q().cpu.get(), M,
         given    ? nullptr
         : sixteen ? (st().wide_cpu ? &*st().wide_cpu : nullptr)
                   : (q().cpu ? &st().eight_cpu[M - kVerifyRows - 1] : nullptr));
  st().ctl->gdn_pend &= ~0xFFu;   // the list replayed the committed rows
}

std::vector<uint16_t> Qwen4ExpEngine::verify_h(uint32_t k) {
  require_spec("verify_h");
  flush_projection();
  if (k > kMaxDraft || (pos() == 0 && q().mtp)) throw std::out_of_range("verify_h: k " + std::to_string(k));
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t M = k + 1;
  l0::Mem tap(st().ctx, l0::MemKind::Device, size_t(kHTapCombines) * M * d.hc_n() * 2);
  ListSpec ls;
  ls.kind = ListKind::Verify;
  ls.M = M;
  ls.opt = cap_;
  ls.h_tap = tap.ptr();
  if (drafter_) {
    ls.df_taps = drafter_->taps().ptr();
    ls.df_layers = &drafter_->tap_layers();
  }
  CapturedStep list = build(st().ctx, model_, model_.parts[0], st().buffers, nullptr, nullptr, ls,
                            q().mtp ? &q().mtp_bind : nullptr);
  const uint32_t p = pos();
  st().ctl->n_active = M;
  if (q().mtp) {
    Control* h = hctl();
    h->pos = p - 1;
    h->n_active = M;
    for (uint32_t r = 0; r < M; ++r) h->cur_token[r] = st().ctl->cur_token[r];
  }
  q().verify_pos = p;
  q().verify_k = k;
  q().last_verify_m = M;
  q().rings = false;
  submit(list);
  st().ctl->gdn_pend &= ~0xFFu;
  std::vector<uint16_t> v(tap.size() / 2);
  st().imm.copy(v.data(), tap.ptr(), tap.size());
  return v;
}

std::vector<std::pair<std::string, double>> Qwen4ExpEngine::profile_wide(uint32_t replays, uint32_t M) {
  const bool wf = M > kVerifyRows;   // a wide-form list: the 16-row one or an 8-row one
  if (wf)
    require_spec("profile_wide");   // the drafter's 8-row lists too
  else
    require_mtp("profile_wide");    // the 1..4-row lists' head pass
  if (M != kWideRows && (M < 1 || M > (eight_ ? kDfRows : kVerifyRows)))
    throw std::out_of_range("profile_wide: M " + std::to_string(M));
  ProfileEvents prof(st().ctx);
  ListSpec ls;
  ls.kind = wf ? ListKind::Wide : ListKind::Verify;
  ls.M = M;
  ls.opt = cap_;
  ls.prof = &prof;
  if (q().cpu && wf) ls.cpu = q().cpu.get();   // a wide-form list as it runs: with the CPU route where it is on
  if (drafter_ && wf) {   // the drafter's lists write its taps
    ls.df_taps = drafter_->taps().ptr();
    ls.df_layers = &drafter_->tap_layers();
  }
  CapturedStep list = build(st().ctx, model_, model_.parts[0], st().buffers, nullptr, nullptr, ls,
                            q().mtp ? &q().mtp_bind : nullptr);
  std::vector<std::pair<std::string, double>> out;
  double wall = 0, span = 0;   // span: the first launch's start to the last one's end on the device
  // "d0 " ahead of each label: the two-card engine's labels name the card
  for (size_t k = 0; k < list.kernel_count; ++k) out.emplace_back("d0 " + list.labels[k], 0.0);
  for (uint32_t r = 0; r < replays; ++r) {
    for (l0::Event& e : prof.events) e.reset();
    if (wf) {
      // the drafter's own drafts: rows of one repeated id share their experts, and the MoE reads fewer than a round's
      if (drafter_ && M - 1 <= max_draft())
        draft_tap(M - 1, 0.0f, 0);
      else
        for (uint32_t i = 0; i + 1 < M; ++i) set_draft_input(i, pending());
      if (q().cpu) q().cpu->before_step(M);
      const auto t0 = std::chrono::steady_clock::now();
      verify_wide(M, &list);
      wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / replays;
    } else {
      for (uint32_t i = 0; i + 1 < M; ++i) set_draft_input(i, pending());
      const uint32_t p = pos();
      st().ctl->n_active = M;
      Control* h = hctl();
      h->pos = p - 1;
      h->n_active = M;
      for (uint32_t r = 0; r < M; ++r) h->cur_token[r] = st().ctl->cur_token[r];
      q().verify_pos = p;
      q().verify_k = M - 1;
      q().last_verify_m = M;
      q().rings = false;
      submit(list);
      st().ctl->gdn_pend &= ~0xFFu;
    }
    commit(0, verify_ids()[0]);
    for (size_t k = 0; k < list.kernel_count; ++k) out[k].second += prof.events[k].duration_us() / replays;
    span += prof.events[list.kernel_count - 1].elapsed_us(prof.events[0]) / replays;
  }
  if (wf) out.emplace_back("host wall ms", wall * 1000);
  out.emplace_back("d0 span", span);
  return out;
}

void Qwen4ExpEngine::verify(uint32_t k) {
  common::round_verify();
  require_spec("verify");
  flush_projection();   // the verify rewrites the taps
  if (k == kWideK) return verify_wide(kWideRows);
  const uint32_t p = pos();
  // the head's KV pass reads R_{p-1}: no verify at pos 0 with the head (the drafter's lists have none)
  if (k > (eight_ ? kDfRows - 1 : kMaxDraft) || (p == 0 && q().mtp) || size_t(p) + k + 1 > max_len_)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: k " + std::to_string(k) + " at pos " +
                             std::to_string(p) + " (max_verify_k() = " + std::to_string(max_verify_k()) +
                             "; pos must be >= 1 and pos + k + 1 <= max_len " + std::to_string(max_len_) + ")");
  if (k > kMaxDraft) return verify_wide(k + 1);   // an 8-row list
  Control* c = st().ctl;
  for (uint32_t r = 0; r <= k; ++r)
    if (c->cur_token[r] >= model_.desc.vocab)
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: id " + std::to_string(c->cur_token[r]) +
                               " in row " + std::to_string(r) + " is outside the vocabulary");
  c->n_active = k + 1;
  // The head's KV pass over the same rows at p - 1 .. p + k - 1: row r is (hh[r], x_{p+r}).
  if (q().mtp) {
    Control* h = hctl();
    h->pos = p - 1;
    h->n_active = k + 1;
    for (uint32_t r = 0; r <= k; ++r) h->cur_token[r] = c->cur_token[r];
  }
  q().verify_pos = p;
  q().verify_k = k;
  q().last_verify_m = k + 1;
  q().rings = false;
  submit(st().verify[k], false, q().cpu.get(), k + 1, q().cpu ? &st().verify_cpu[k] : nullptr);
  // the lists replayed the committed rows; a second replay must not (gdn_step.cl, DEFERRED)
  st().ctl->gdn_pend &= ~0xFFu;
}

void Qwen4ExpEngine::verify_rows(const std::vector<Run>& runs) {
  common::round_verify();
  rows_top_read_ = false;
  if (held_.on_cards()) draft_end();
  const std::string who = "runtime::qwen4exp::Qwen4ExpEngine::verify_rows: ";
  const uint32_t most = (group1_ ? 2 : 1) * (kWideRows / kVerifyRows);
  if (runs.empty() || runs.size() > most)
    throw std::invalid_argument(who + std::to_string(runs.size()) + " requests, 1.." + std::to_string(most));
  std::vector<uint32_t> slots;
  for (const Run& r : runs) slots.push_back(r.slot);
  std::map<uint32_t, std::vector<uint32_t>> ids;
  if (spans(slots)) {   // over both groups: the 32-row list, 4 rows each
    std::vector<uint32_t> ks;
    for (const Run& r : runs) {
      if (r.k > kMaxDraft) throw std::invalid_argument(who + "k " + std::to_string(r.k));
      ks.push_back(r.k);
    }
    // the deepest K 0 or 1: the narrow list at 1 or 2 rows a request (the one rows_price priced)
    const uint32_t stride = narrow_stride(ks, narrow_ && narrow_on_);
    verify_group(runs, kAllRows, ids, stride < kVerifyRows ? stride : 0);
  } else {
    std::array<std::vector<Run>, 2> part;
    for (const Run& r : runs) part[group_of(r.slot)].push_back(r);
    for (uint32_t g = 0; g < 2; ++g)   // each group's K by its count of requests (a group's lone run its own verify)
      for (const Run& r : part[g])
        if (r.k > rows_max_k(uint32_t(part[g].size()), g)) throw std::invalid_argument(who + "k " + std::to_string(r.k));
    if (!part[0].empty() && !part[1].empty()) draft_end();   // two lists, one after the other: no draft behind them
    for (uint32_t g = 0; g < 2; ++g)
      if (!part[g].empty()) verify_group(part[g], g, ids);
  }
  rows_runs_ = runs;   // the argmaxes back to back in the call's order
  rows_ids_.clear();
  for (const Run& r : runs) rows_ids_.insert(rows_ids_.end(), ids[r.slot].begin(), ids[r.slot].end());
}

void Qwen4ExpEngine::verify_group(const std::vector<Run>& runs, uint32_t g,
                                  std::map<uint32_t, std::vector<uint32_t>>& ids, uint32_t stride) {
  common::round_verify();
  // each request's calls act on it: bound on this thread for the call, as bind() binds a request's own thread
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  const auto use = [&](uint32_t s) {
    bound_serial_ = serial_;
    bound_seq_ = s;
  };
  RowVerify w = prepare_verify_rows(runs, ids, g, stride);
  if (!w.list) return;   // the requests verified on their own lists
  Stage& G = *row_set(w.g).st;
  std::vector<ze_command_list_handle_t> h;
  for (uint32_t sq : w.commits) h.push_back(seqs_[sq]->st->wide_commit->list.handle());
  h.push_back(w.list->handle());
  uint32_t last = 0;   // the step's rows end at `last`
  for (size_t i = 0; i < runs.size(); ++i) last = std::max(last, w.row0[i] + runs[i].k + 1);
  G.step_top.drop();
  if (rows_top_ && G.top)
    if (l0::CmdList* top = G.step_top.list(stage_ctx(), *G.top, G.buffers.logits.ptr(), G.buffers.logits.size(), last,
                                           G.buffers.attn_part.ptr(), G.buffers.attn_part.size()))
      h.push_back(top->handle());
  rows_top_read_ = h.back() != w.list->handle();
  // the idle requests' Controls as they were afterwards (their next step replays their committed rows)
  const auto restore = [&] {
    for (size_t i = 0; i < w.idle.size(); ++i) {
      Control* c = seqs_[w.idle[i]]->st->ctl;
      c->n_active = w.held[i].first;
      c->gdn_pend = w.held[i].second;
    }
  };
  Stage::TraceList* row_tl = G.trace_anchor ? G.trace_prof_for(w.list->handle()) : nullptr;
  const bool row_tl_ok = row_tl && G.reset_trace_prof(row_tl);
  // The device gathers wait for each request's SSD n-gram reads.
  for (uint32_t sq : w.order) {
    use(sq);
    if (!q().ple) continue;
    q().ple_ready->host_reset();
    q().ple->begin(st().ctl->pos, st().ctl->cur_token, st().ctl->n_active);
  }
  std::unique_lock<std::shared_mutex> alone;
  std::shared_lock<std::shared_mutex> running;
  struct CpuReset {
    CpuExperts* cpu;
    ~CpuReset() {
      if (cpu) cpu->reset();
    }
  } cpu_guard{nullptr};
  std::exception_ptr ple_err;
  {
    char rargs[64];
    if (common::chrome_trace::enabled()) {
      std::snprintf(rargs, sizeof(rargs), "\"n\":%u,\"reqs\":%zu", G.ctl->n_active, runs.size());
    }
    common::chrome_trace::ScopedSpan rsp(common::chrome_trace::kPidCpu, common::chrome_trace::current_main_tid(),
                                         "step", "q4_submit_wait", common::chrome_trace::enabled() ? rargs : "");
    try {
      if (pf_lend_ && pf_lend_(false, false)) {
        const std::unique_lock lend_lock(run_mu_);
        pf_lend_(true, false);
      }
      if (w.cpu) {
        alone = std::unique_lock(run_mu_);
        w.cpu->before_step(w.list_m, G.ctl->cut_rows);
        cpu_guard.cpu = w.cpu;
      } else {
        running = std::shared_lock(run_mu_);
      }
      G.queue.execute(uint32_t(h.size()), h.data(), &G.fence);
    } catch (...) {
      cpu_guard.cpu = nullptr;
      if (w.cpu) w.cpu->reset();
      alone = {};
      running = {};
      restore();
      throw;
    }
    common::round_rows();
    const auto until = Q4PleStage::Clock::now() + Q4PleStage::kLimit;
    for (uint32_t sq : w.order) {
      use(sq);
      if (!q().ple) continue;
      try {
        q().ple->finish(until);
      } catch (...) {
        if (!ple_err) ple_err = std::current_exception();
      }
      q().ple_ready->host_signal();
    }
  }
  if (held_.at == HeldDraft::At::Asked) {
    const uint32_t from = w.g == kAllRows ? 0 : w.g * kWideRows;   // the group's first row in the drafter's row taps
    held_.most.clear();
    for (size_t i = 0; i < runs.size(); ++i)
      held_.most.push_back({runs[i].slot, from + w.row0[i], runs[i].k + 1, seqs_[runs[i].slot]->verify_pos});
    try {
      submit_behind(G);
    } catch (...) {   // thrown once the verify has ended, as a failed n-gram read
      if (!ple_err) ple_err = std::current_exception();
    }
  }
  G.fence.wait();
  if (row_tl_ok) G.emit_trace_prof(row_tl, "q4_verify_rows");
  cpu_guard.cpu = nullptr;
  G.trace_routes(model_.parts[0], model_.desc, G.ctl->n_active);
  if (pf_decode_route_) pf_decode_route_(G.imm, G.buffers, G.ctl->n_active, G.ctl->cut_rows);
  alone = {};
  running = {};
  restore();
  for (size_t i = 0; i < runs.size(); ++i) {
    const Run& r = runs[i];
    use(r.slot);
    q().verify_k = r.k;
    q().last_verify_m = w.per[i];
    q().rings = w.per[i] == kDfRows;   // an 8-row run's commit list writes its ring slots
    q().rows_at = w.row0[i];
    q().rows_g = w.g;
    // The next list must not replay the committed rows twice.
    st().ctl->gdn_pend &= ~0xFFu;
    const uint32_t* v = verify_ids();
    ids[r.slot].assign(v, v + r.k + 1);
  }
  if (ple_err) {   // the list ran over what the stagings held, and no request's rows are committed
    for (const Run& r : runs) {
      use(r.slot);
      q().broken = true;
    }
    std::rethrow_exception(ple_err);
  }
}

Qwen4ExpEngine::RowVerify Qwen4ExpEngine::prepare_verify_rows(const std::vector<Run>& runs,
                                                             std::map<uint32_t, std::vector<uint32_t>>& ids,
                                                             uint32_t g, uint32_t stride) {
  RowSet& G = row_set(g);
  // the 32-row list: every request's 4 rows at its slot x 4 (a narrow list: its `stride` rows at its slot x stride)
  const bool all32 = g == kAllRows, narrow = stride != 0;
  if (!narrow) stride = kVerifyRows;
  const uint32_t width = narrow ? narrow_width(uint32_t(seqs_.size()), stride) : all32 ? kTpRows : kWideRows;
  const std::string who = "runtime::qwen4exp::Qwen4ExpEngine::verify_rows: ";
  if (runs.empty() || runs.size() * stride > width)
    throw std::invalid_argument(who + std::to_string(runs.size()) + " requests, 1.." + std::to_string(width / stride));
  for (size_t i = 0; i < runs.size(); ++i) {
    if (runs[i].slot >= seqs_.size()) throw std::out_of_range(who + "no request " + std::to_string(runs[i].slot));
    for (size_t k = 0; k < i; ++k)
      if (runs[k].slot == runs[i].slot) throw std::invalid_argument(who + "request " + std::to_string(runs[i].slot) + " twice");
  }
  // each request's calls act on it: bound on this thread for the call, as bind() binds a request's own thread
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  const auto use = [&](uint32_t s) {
    bound_serial_ = serial_;
    bound_seq_ = s;
  };
  // each run's rows (verify_row_widths): two requests beside the drafter with a draft past kMaxDraft 8 rows each,
  // three the one past it 8, else 4 (the 32-row list: 4 each)
  std::vector<uint32_t> ks;
  for (const Run& r : runs) ks.push_back(r.k);
  const std::vector<uint32_t> per = all32 ? std::vector<uint32_t>(ks.size(), stride)
                                          : verify_row_widths(ks, !G.lists8.empty(), !G.lists84.empty());
  // the shared list: one card, the head or the drafter, room for its rows in every request
  bool one = !G.st || runs.size() == 1;   // a lone run at any K: its own verify
  if (per.empty() && !one) throw std::invalid_argument(who + "drafts no list of " + std::to_string(runs.size()) + " takes");
  for (size_t i = 0; i < runs.size() && !one; ++i) {
    use(runs[i].slot);
    // (the scheduler took the pages of its k + 1 rows: with none free for the rows its run is padded to, every request
    // on its own list, whose rows are not padded)
    if (size_t(pos()) + per[i] > max_len_ || !take_pages(pos() + per[i])) one = true;
  }
  if (one) {   // each its own verify
    for (const Run& r : runs) {
      use(r.slot);
      verify(r.k);
      const uint32_t* v = verify_ids();
      ids[r.slot].assign(v, v + r.k + 1);
    }
    return {};
  }
  // the list's runs in slot order (one list a set of requests; the 32-row list's every request, request q at rows
  // q x 4): run i of the call is the list's run at[i]
  std::vector<uint32_t> order;
  for (const Run& r : runs) order.push_back(r.slot);
  std::sort(order.begin(), order.end());
  std::vector<uint32_t> at(runs.size()), row0(runs.size(), 0);
  for (size_t i = 0; i < runs.size(); ++i)
    at[i] = uint32_t(std::find(order.begin(), order.end(), runs[i].slot) - order.begin());
  uint32_t wide = ~0u, all = 0;   // the run at kDfRows among more than two (its list's key), the list's rows
  for (size_t i = 0; i < runs.size(); ++i) {
    if (all32) {
      row0[i] = runs[i].slot * stride;
      all = std::max(all, row0[i] + stride);
      continue;
    }
    for (size_t j = 0; j < runs.size(); ++j)
      if (at[j] < at[i]) row0[i] += per[j];
    all += per[i];
    if (per[i] == kDfRows && runs.size() > 2) wide = runs[i].slot;
  }
  const std::vector<uint32_t> key = all32 ? every_slot() : order;
  std::vector<uint32_t> idle;   // the 32-row list's requests that do not step
  if (all32)
    for (uint32_t sq : key)
      if (!std::ranges::binary_search(order, sq)) idle.push_back(sq);
  Control* rc = G.st->ctl;
  rc->n_active = all;
  // each run's rows past its drafts, the idle requests' rows below the last run's: the MoE plans none of their pairs
  rc->cut_rows = 0;
  for (size_t i = 0; i < runs.size(); ++i)
    for (uint32_t r = runs[i].k + 1; r < per[i]; ++r) rc->cut_rows |= 1u << (row0[i] + r);
  for (uint32_t sq : idle)
    if (sq * stride < all) rc->cut_rows |= ((1u << stride) - 1) << (sq * stride);
  // the 32-row list embeds from deep_cur; a narrow list as the 8- and 16-row lists (its idle rows' ids in range)
  const bool deep = all32 && !narrow;
  if (deep) std::fill(std::begin(rc->deep_cur), std::begin(rc->deep_cur) + kTpRows, 0u);
  if (narrow) {
    std::fill(std::begin(rc->wide_cur), std::begin(rc->wide_cur) + width, 0u);
    std::fill(std::begin(rc->cur_token), std::begin(rc->cur_token) + std::min(width, kDfRows), 0u);
  }
  uint32_t end = 0;   // the deepest row's position + 1
  std::vector<uint32_t> commits;
  for (size_t i = 0; i < runs.size(); ++i) {
    use(runs[i].slot);
    claim();
    require_spec("verify_rows");
    if (q().lent) throw std::logic_error(who + "a request whose buffers are lent");
    if (q().broken) throw std::runtime_error("prefill: a chunk failed earlier in this session; reset() first");
    flush_projection();   // the shared verify overwrites the taps even when the request did not draft
    if (!settle()) throw std::runtime_error(who + "request " + std::to_string(runs[i].slot) + "'s step is still running");
    const uint32_t p = pos();
    if (p == 0) throw std::runtime_error(who + "request " + std::to_string(runs[i].slot) + " at pos 0");
    Control* c = st().ctl;
    const uint32_t n = per[i];
    const bool eight = n == kDfRows;
    for (uint32_t r = runs[i].k + 1; r < n; ++r) c->cur_token[r] = c->cur_token[runs[i].k];
    for (uint32_t r = 0; r < n; ++r) {
      if (c->cur_token[r] >= model_.desc.vocab)
        throw std::runtime_error(who + "id " + std::to_string(c->cur_token[r]) + " in row " + std::to_string(r) +
                                 " of request " + std::to_string(runs[i].slot) + " is outside the vocabulary");
      if (deep) {   // the 32-row list embeds from deep_cur
        rc->deep_cur[row0[i] + r] = c->cur_token[r];
        continue;
      }
      rc->wide_cur[row0[i] + r] = c->cur_token[r];
      if (all <= kDfRows) rc->cur_token[row0[i] + r] = c->cur_token[r];   // the 8-row list embeds from cur_token
    }
    c->n_active = n;
    if (eight) {   // its wide parts' ids (the PLE gather, the commit list's rings)
      std::copy(c->cur_token, c->cur_token + n, c->wide_cur);
      q().wide_x0 = c->cur_token[0];
    }
    if (q().mtp) {
      Control* h = hctl();
      h->pos = p - 1;
      h->n_active = n;
      for (uint32_t r = 0; r < n; ++r) h->cur_token[r] = c->cur_token[r];
    }
    need_pages(p + n, "a verify");
    q().verify_pos = p;
    end = std::max(end, p + n);
  }
  // the idle requests' Controls in the list: no rows and no committed rows to replay; their gathers' wait passes
  std::vector<std::pair<uint32_t, uint32_t>> held;
  for (uint32_t sq : idle) {
    Seq& o = *seqs_[sq];
    Control* c = o.st->ctl;
    held.emplace_back(c->n_active, c->gdn_pend);
    c->n_active = 0;
    c->gdn_pend &= ~0xFFu;
    if (o.ple) o.ple_ready->host_signal();
  }
  const bool two8 = !all32 && runs.size() == 2 && per[0] == kDfRows, two4 = !all32 && two_short(ks, g);
  const uint32_t list_m = two4 ? kDfRows : width;
  // also cut dead tail rows past `all` so neither GPU nor CPU computes unused rows
  for (uint32_t r = all; r < list_m; ++r) rc->cut_rows |= 1u << r;
  CpuExperts* const cpu = seqs_[0]->cpu.get();
  const bool use_cpu = !narrow && cpu && cpu->on(list_m) &&
                       !(wide != ~0u ? G.cpu_lists84.empty() : (two8 ? G.cpu_lists8 : two4 ? G.cpu_lists2 : G.cpu_lists).empty());
  CapturedStep& step = narrow ? G.narrow.at(stride)
                       : use_cpu ? (wide != ~0u ? G.cpu_lists84.at({order, wide})
                                                : (two8 ? G.cpu_lists8 : two4 ? G.cpu_lists2 : G.cpu_lists).at(key))
                       : wide != ~0u ? G.lists84.at({order, wide})
                                     : (two8 ? G.lists8 : two4 ? G.lists2 : G.lists).at(key);
  if (const uint32_t reach = list_reach(step, rows_least_, end, max_len_)) {
    rows_reach_ = reach;
    common::round_records("another reach", key, [&] {
      step.replace(rows_list(g, key, narrow ? stride : two8 ? kDfRows : kVerifyRows, wide, list_m, use_cpu ? cpu : nullptr));
    });
  }
  for (const Run& r : runs)
    if (std::exchange(seqs_[r.slot]->st->commit_pending, false)) commits.push_back(r.slot);
  return {std::move(order), std::move(at), per, std::move(row0), &step.list, g, list_m, use_cpu ? cpu : nullptr, std::move(idle), std::move(held),
          std::move(commits)};
}

std::vector<std::pair<std::string, double>> Qwen4ExpEngine::profile_rows(const std::vector<Run>& runs, uint32_t replays) {
  const bool df = drafter_ != nullptr;
  if (!rows_built() || runs.size() < 2 || (!mtp() && !df))
    throw std::logic_error("profile_rows: no verify over several requests on one card");
  // beside the drafter, runs past kMaxDraft drafts take the 8-row runs' list (build_rows' lists8)
  const bool eight = df && std::any_of(runs.begin(), runs.end(), [](const Run& r) { return r.k > kMaxDraft; });
  std::vector<uint32_t> order;
  for (const Run& r : runs) order.push_back(r.slot);
  std::sort(order.begin(), order.end());
  // runs over both groups: the 32-row list (4 rows each, its one list under every request)
  const uint32_t g = spans(order) ? kAllRows : group_of(order[0]);
  if (g != kAllRows && std::ranges::any_of(order, [&](uint32_t sq) { return group_of(sq) != g; }))
    throw std::invalid_argument("profile_rows: the runs of one group");
  if (g == kAllRows && eight) throw std::invalid_argument("profile_rows: the 32-row list's runs take 4 rows");
  RowSet& G = row_set(g);
  std::vector<uint32_t> ks;
  for (const Run& r : runs) ks.push_back(r.k);
  const bool two4 = g != kAllRows && !eight && two_short(ks, g);
  const uint32_t list_m = g == kAllRows ? kTpRows : two4 ? kDfRows : kWideRows;
  const std::vector<uint32_t> key = g == kAllRows ? every_slot() : order;
  const uint32_t stride = g == kAllRows ? narrow_stride(ks, narrow_ && narrow_on_) : 0;
  std::vector<RowRun> rr;
  for (uint32_t sq : key)
    rr.push_back({&seqs_[sq]->st->buffers, df ? nullptr : &seqs_[sq]->mtp_bind,
                  eight ? kDfRows : stride ? stride : kVerifyRows});
  ProfileEvents prof(G.st->ctx);
  ListSpec ls;
  ls.kind = ListKind::Verify;
  ls.M = stride ? narrow_width(uint32_t(seqs_.size()), stride) : list_m;
  ls.opt = cap_;
  ls.runs = rr;
  ls.prof = &prof;
  for (const Run& u : runs) ls.reach = std::max(ls.reach, seqs_[u.slot]->st->ctl->pos + kTpRows * replays);
  ls.reach = rows_reach(rows_reach_, ls.reach, max_len_);
  CpuExperts* const cpu = seqs_[0]->cpu.get();
  auto& cpu_lists = eight ? G.cpu_lists8 : two4 ? G.cpu_lists2 : G.cpu_lists;
  const bool use_cpu = !stride && cpu && cpu->on(list_m) && !cpu_lists.empty();
  if (use_cpu) ls.cpu = cpu;
  if (df) {   // the taps as build_rows' lists write them (a group's from row kWideRows g)
    const size_t tap_row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
    ls.df_taps = static_cast<uint8_t*>(drafter_->rows_taps().ptr()) + (g == kAllRows ? 0 : g * kWideRows) * tap_row;
    ls.df_layers = &drafter_->tap_layers();
  }
  CapturedStep profiled = build(G.st->ctx, model_, model_.parts[0], G.st->buffers, nullptr, nullptr, ls);
  auto& lists = use_cpu ? cpu_lists : (eight ? G.lists8 : two4 ? G.lists2 : G.lists);
  order = key;   // the profiled list's key below
  // verify_rows replays the profiled list, the captured one back after
  auto kept = stride ? decltype(lists.extract(key)){} : lists.extract(key);
  auto kept_narrow = stride ? G.narrow.extract(stride) : decltype(G.narrow.extract(stride)){};
  if (stride) G.narrow.emplace(stride, std::move(profiled));
  else lists.emplace(key, std::move(profiled));
  const CapturedStep& shown = stride ? G.narrow.at(stride) : lists.at(key);
  std::vector<std::pair<std::string, double>> out;
  const size_t n = shown.kernel_count;
  for (size_t k = 0; k < n; ++k) out.emplace_back("d0 " + shown.labels[k], 0.0);
  double wall = 0, span = 0;   // span: the first launch's start to the last one's end on the device
  const uint32_t was = seq_;
  for (uint32_t r = 0; r < replays; ++r) {
    for (l0::Event& e : prof.events) e.reset();
    if (df) {   // as profile_wide: the drafter's own drafts
      std::vector<DraftRun> dr;
      for (const Run& u : runs)
        if (u.k > 0) dr.push_back({u.slot, u.k, 0.0f, 0});
      if (!dr.empty()) draft_tap_rows(dr);
    }
    for (const Run& u : runs) {
      seq_ = u.slot;
      for (uint32_t i = 0; !df && i < u.k; ++i) set_draft_input(i, pending());
    }
    const auto t0 = std::chrono::steady_clock::now();
    verify_rows(runs);
    wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / replays;
    for (const Run& u : runs) {
      seq_ = u.slot;
      commit(0, verify_ids()[0]);
    }
    for (size_t k = 0; k < n; ++k) out[k].second += prof.events[k].duration_us() / replays;
    span += prof.events[n - 1].elapsed_us(prof.events[0]) / replays;
  }
  seq_ = was;
  if (stride) {
    G.narrow.erase(stride);
    G.narrow.insert(std::move(kept_narrow));
  } else {
    lists.erase(order);
    lists.insert(std::move(kept));
  }
  out.emplace_back("host wall ms", wall * 1000);
  out.emplace_back("d0 span", span);
  return out;
}

void Qwen4ExpEngine::draft_rows(const std::vector<Run>& runs,
                                std::function_ref<uint32_t(size_t, uint32_t, uint32_t)> pick) {
  const std::string who = "runtime::qwen4exp::Qwen4ExpEngine::draft_rows: ";
  const uint32_t most = draft_rows_most();
  if (runs.empty() || runs.size() > most)
    throw std::invalid_argument(who + std::to_string(runs.size()) + " requests, 1.." + std::to_string(most));
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  const auto use = [&](uint32_t s) {
    bound_serial_ = serial_;
    bound_seq_ = s;
  };
  draft_runs_ = runs;
  draft_step_ = 0;
  if (!rows_built() || runs.size() == 1) {   // each its own chain
    for (size_t m = 0; m < runs.size(); ++m) {
      use(runs[m].slot);
      draft(runs[m].k, [&](uint32_t i) {
        draft_step_ = i;
        return pick(m, i, hctl()->out_token[0]);
      });
    }
    return;
  }
  uint32_t deepest = 0;
  for (size_t m = 0; m < runs.size(); ++m) {
    if (runs[m].slot >= seqs_.size()) throw std::out_of_range(who + "no request " + std::to_string(runs[m].slot));
    for (size_t j = 0; j < m; ++j)
      if (runs[j].slot == runs[m].slot) throw std::invalid_argument(who + "request " + std::to_string(runs[m].slot) + " twice");
    use(runs[m].slot);
    claim();
    require_mtp("draft_rows");
    if (q().broken) throw std::runtime_error("prefill: a chunk failed earlier in this session; reset() first");
    const uint32_t k = runs[m].k;
    if (k == 0 || k > kMaxDraft || k > max_verify_k())
      throw std::runtime_error(who + "k " + std::to_string(k) + " is outside [1, max_verify_k() = " +
                               std::to_string(max_verify_k()) + "]");
    if (!settle()) throw std::runtime_error(who + "a step is still running");
    const uint32_t p = pos();
    need_pages(p + k, "a draft chain");
    Control* h = hctl();   // the chain as draft()'s: step i at p - 1 + i, step 0's token the pending x_p
    h->pos = p - 1;
    h->n_active = 1;
    h->cur_token[0] = st().ctl->cur_token[0];
    q().draft_ids.clear();
    deepest = std::max(deepest, k);
  }
  for (uint32_t i = 0; i < deepest; ++i) {
    std::vector<size_t> live;   // the requests still drafting, in slot order (the list's runs)
    for (size_t m = 0; m < runs.size(); ++m)
      if (runs[m].k > i) live.push_back(m);
    std::sort(live.begin(), live.end(), [&](size_t a, size_t b) { return runs[a].slot < runs[b].slot; });
    draft_step_ = i;
    for (uint32_t g = 0; g < 2; ++g) {   // each row group's still drafting in its own list (a set of a group)
      std::vector<size_t> part;
      for (size_t m : live)
        if (group_of(runs[m].slot) == g) part.push_back(m);
      if (part.empty()) continue;
      if (part.size() == 1) {   // its own step-i list
        use(runs[part[0]].slot);
        Stage& L = st();
        Stage::TraceList* draft_tl = L.trace_anchor ? L.trace_prof_for(L.drafts[i].list.handle()) : nullptr;
        const bool draft_tl_ok = draft_tl && L.reset_trace_prof(draft_tl);
        {
          char dargs[48];
          if (common::chrome_trace::enabled())
            std::snprintf(dargs, sizeof(dargs), "\"pos\":%u,\"draft\":%u", hctl()->pos, i);
          common::chrome_trace::ScopedSpan dsp(common::chrome_trace::kPidCpu, common::chrome_trace::current_main_tid(),
                                               "step", "q4_draft_wait", common::chrome_trace::enabled() ? dargs : "");
          L.queue.execute(L.drafts[i].list, &L.fence);
          L.fence.wait();
        }
        if (draft_tl_ok) L.emit_trace_prof(draft_tl, "q4_draft");
        continue;
      }
      std::vector<uint32_t> order;
      for (size_t m : part) order.push_back(runs[m].slot);
      CapturedStep& list = rows_drafts_.at({order, i});
      Stage& G = *groups_[g].st;
      Control* rc = G.ctl;   // the shared launches' rows: request r's token in row r
      rc->n_active = uint32_t(part.size());
      for (size_t r = 0; r < part.size(); ++r) {
        use(runs[part[r]].slot);
        rc->cur_token[r] = hctl()->cur_token[0];
      }
      Stage::TraceList* rdraft_tl = G.trace_anchor ? G.trace_prof_for(list.list.handle()) : nullptr;
      const bool rdraft_tl_ok = rdraft_tl && G.reset_trace_prof(rdraft_tl);
      const std::shared_lock running(run_mu_);
      {
        char dargs[48];
        if (common::chrome_trace::enabled())
          std::snprintf(dargs, sizeof(dargs), "\"reqs\":%zu,\"draft\":%u", part.size(), i);
        common::chrome_trace::ScopedSpan dsp(common::chrome_trace::kPidCpu, common::chrome_trace::current_main_tid(),
                                             "step", "q4_draft_wait", common::chrome_trace::enabled() ? dargs : "");
        G.queue.execute(list.list, &G.fence);
        G.fence.wait();
      }
      if (rdraft_tl_ok) G.emit_trace_prof(rdraft_tl, "q4_draft_rows");
    }
    for (size_t m : live) {
      use(runs[m].slot);
      Control* h = hctl();
      const uint32_t d = pick(m, i, h->out_token[0]);
      if (d >= model_.desc.vocab) throw std::runtime_error(who + "picked id " + std::to_string(d) + " is outside the vocabulary");
      h->cur_token[0] = d;
      q().draft_ids.push_back(d);
      st().ctl->cur_token[1 + i] = d;
      if (q().ple) q().ple->ahead(pos(), st().ctl->cur_token, i + 1);
    }
  }
}

void Qwen4ExpEngine::read_draft_row_logits_into(float* host, uint32_t m) {
  if (m >= draft_runs_.size()) throw std::out_of_range("read_draft_row_logits_into: request " + std::to_string(m));
  const uint64_t serial = bound_serial_;
  const uint32_t seq = bound_seq_;
  bound_serial_ = serial_;
  bound_seq_ = draft_runs_[m].slot;
  read_draft_logits_into(host, draft_step_);
  bound_serial_ = serial;
  bound_seq_ = seq;
}

void Qwen4ExpEngine::read_draft_row_top_logits_into(uint32_t* ids, float* logits, uint32_t m) {
  if (m >= draft_runs_.size()) throw std::out_of_range("read_draft_row_top_logits_into: request " + std::to_string(m));
  const uint64_t serial = bound_serial_;
  const uint32_t seq = bound_seq_;
  bound_serial_ = serial_;
  bound_seq_ = draft_runs_[m].slot;
  read_draft_top_logits_into(ids, logits, draft_step_);
  bound_serial_ = serial;
  bound_seq_ = seq;
}

void Qwen4ExpEngine::read_rows_logits_into(float* host, uint32_t r0, uint32_t n) {
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  uint32_t at = 0;
  for (const Run& r : rows_runs_) {   // the run holding rows r0 .. r0 + n - 1 of the back-to-back argmaxes
    if (r0 >= at && r0 + n <= at + r.k + 1) {
      bound_serial_ = serial_;
      bound_seq_ = r.slot;
      if (r0 == at) return read_logits_into(host, n);
      std::vector<float> all(size_t(r0 - at + n) * model_.desc.vocab);
      read_logits_into(all.data(), r0 - at + n);
      std::memcpy(host, all.data() + size_t(r0 - at) * model_.desc.vocab, size_t(n) * model_.desc.vocab * 4);
      return;
    }
    at += r.k + 1;
  }
  throw std::out_of_range("read_rows_logits_into: rows " + std::to_string(r0) + " + " + std::to_string(n));
}

void Qwen4ExpEngine::commit(uint32_t j, uint32_t next_token, bool defer_projection) {
  require_spec("commit");
  if (q().verify_k == kNoVerify || j > q().verify_k)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::commit: j " + std::to_string(j) +
                             (q().verify_k == kNoVerify ? " with no verify() pending"
                                                     : " exceeds the last verify's k " + std::to_string(q().verify_k)));
  // rows 0..j are what the next launch replays into the GDN state - they sit in the parity the verify wrote,
  // the other one (gdn_step.cl, DEFERRED). Row j's pre-mixer H (hh row 1 + j) is the next iteration's R_{pos-1}.
  Control* c = st().ctl;
  c->gdn_pend = (j + 1) | ((((c->gdn_pend >> 8) & 1u) ^ 1u) << 8);
  c->pos = q().verify_pos + j + 1;
  c->n_active = 1;
  c->cur_token[0] = next_token;
  if (q().ple) q().ple->ahead(q().verify_pos + j + 1, &next_token, 0);   // the next list's row 0
  const size_t row = size_t(model_.desc.hc_n()) * 2;
  if (q().mtp) st().imm.copy(q().mtp->hh_row(0), q().mtp->hh_row(1 + j), row);
  if (q().rings) {
    // A wide-form list wrote no ring slot: the commit list writes rows 0..j's (the head's at pos - 1). Row 0's id is
    // the verify's (the 16-row list's argmax moved wide_cur[0]).
    Stage& s = st();
    c->wide_cur[0] = q().wide_x0;
    Control* cc = s.commit_ctl->as<Control>();
    cc->pos = q().verify_pos;
    cc->n_active = j + 1;
    std::memcpy(cc->wide_cur, c->wide_cur, sizeof(cc->wide_cur));
    if (s.commit_hctl) {
      Control* hc = s.commit_hctl->as<Control>();
      hc->pos = q().verify_pos - 1;
      hc->n_active = j + 1;
    }
    // beside the drafter, deferred with the projection: the commit list rides the next list's submission (nothing
    // between reads the rings: the draft list reads the drafter's)
    st().commit_pending = true;
    if (!(defer_projection && drafter_)) flush_commit();
  }
  q().verify_k = kNoVerify;
  // the committed rows' taps (rows 0..j: positions verify_pos .. + j) into the drafter's ring, before anything rewrites the taps - at the front of the next draft's submit when deferred
  if (drafter_) {
    const auto df = df_use();
    // a verify_rows run's first row in the row taps (its group's list writes theirs from row kWideRows g)
    const uint32_t r0 = (q().rows_g == kAllRows ? 0 : q().rows_g * kWideRows) + q().rows_at;
    if (q().rows_at != kNoRows && r0 + j + 1 <= drafter_->rows_projection_rows()) {
      // a verify_rows run: its rows straight from the row taps, in one rows projection with every request's
      rows_commits_.push_back({q().index, r0, j + 1, q().verify_pos});
    } else {
      if (q().rows_at != kNoRows) {   // a verify_rows run past the rows projection: its rows into its session's taps
        const size_t row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
        st().imm.copy(drafter_->taps().ptr(),
                      static_cast<const uint8_t*>(drafter_->rows_taps().ptr()) + r0 * row, (j + 1) * row);
      }
      q().df_pending = &drafter_->projection(q().verify_pos, j + 1);
    }
    if (!defer_projection) flush_projection();
  }
}

// --- the next round's draft behind the running verify (runtime/held_draft.h) ----------------------------------------
bool Qwen4ExpEngine::draft_behind(const std::vector<DraftRun>& runs) {
  draft_end();
  if (!drafter_ || !rows_built() || runs.empty()) return false;
  std::vector<TapDrafter::DraftRun> pass;
  for (const DraftRun& r : runs) pass.push_back({r.slot, r.k, r.temperature, r.seed});
  held_ = {.at = HeldDraft::At::Asked, .passes = {std::move(pass)}};
  return true;
}

void Qwen4ExpEngine::submit_behind(Stage& s) {
  held_.at = HeldDraft::At::None;
  for (const TapDrafter::RowsCommit& c : held_.most)
    if (c.row0 + c.n > drafter_->rows_projection_rows()) return;
  const std::unique_lock df(df_mu_);
  const TapDrafter::SplitRows l = drafter_->rows_lists(held_.passes[0]);
  if (!l.layers) return;   // the runs take more than one pass
  if (!gate_) gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>{&s.ctx});
  std::vector<ze_command_list_handle_t> h{gate_->list(0)};
  for (l0::CmdList* p : drafter_->rows_projection_lists(held_.most)) h.push_back(p->handle());
  for (const TapDrafter::DraftRun& x : held_.passes[0]) h.push_back(seqs_[x.slot]->st->held_in.handle());
  h.push_back(l.layers->handle());
  for (const TapDrafter::DraftRun& x : held_.passes[0]) h.push_back(seqs_[x.slot]->st->held_out.handle());
  if (!s.held_fence) s.held_fence.emplace(s.queue);
  gate_->shut();
  held_on_ = &s;
  s.queue.execute(uint32_t(h.size()), h.data(), &*s.held_fence);
  held_.at = HeldDraft::At::Shut;
}

void Qwen4ExpEngine::release_draft(bool empty) {
  if (!draft_shut()) throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine: no draft waits behind the verify");
  const std::unique_lock df(df_mu_);
  const auto at = [&](uint32_t slot) {
    const Control& c = *seqs_[slot]->st->ctl;
    return TapDrafter::SlotAt{c.pos, max_len_, c.cur_token[0]};
  };
  const std::exception_ptr err = held_.release(*gate_, empty, [&](bool none) {
    drafter_->rows_projection_fill(held_.most, none ? std::vector<TapDrafter::RowsCommit>{} : rows_commits_);
    drafter_->rows_fill(held_.passes[0], at, none);
  });
  if (err) {
    draft_end();
    std::rethrow_exception(err);
  }
  if (!empty) rows_commits_.clear();
}

void Qwen4ExpEngine::draft_end() {
  if (held_.at == HeldDraft::At::None) return;
  if (draft_shut()) release_draft(true);
  if (std::exchange(held_.at, HeldDraft::At::None) == HeldDraft::At::Asked) return;
  held_on_->held_fence->wait();
  if (held_.empty) return;
  drafter_->split_rows_done(held_.passes[0]);
  const auto together = reads_together();
  for (const TapDrafter::DraftRun& x : held_.passes[0]) {
    Seq& s = *seqs_[x.slot];
    if (s.ple) s.ple->ahead(s.st->ctl->pos, s.st->ctl->cur_token, 1, x.k);
  }
}

void Qwen4ExpEngine::recommit(uint32_t j, uint32_t next_token) {
  draft_end();
  Seq& s = q();
  Control* c = s.st->ctl;
  if (s.verify_k != kNoVerify || s.rows_at == kNoRows || j >= c->pos - s.verify_pos || (s.rings && !s.st->commit_pending))
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine::recommit: no commit of a row step to shorten to " +
                           std::to_string(j + 1) + " rows");
  c->gdn_pend = (j + 1) | (c->gdn_pend & 0x100u);
  c->pos = s.verify_pos + j + 1;
  c->n_active = 1;
  c->cur_token[0] = next_token;
  if (s.rings) s.st->commit_ctl->as<Control>()->n_active = j + 1;
  if (s.ple) s.ple->ahead(s.verify_pos + j + 1, &next_token, 0);
}

void Qwen4ExpEngine::flush_commit() {
  const common::RoundCommit commit_part;
  if (std::exchange(st().commit_pending, false)) {
    st().queue.execute(st().wide_commit->list, &st().fence);
    q().pending = true;
  }
  if (!settle())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the commit list is still running after " +
                             std::to_string(opt_.timeout_ms) + " ms");
}

void Qwen4ExpEngine::flush_projection(bool rows) {
  const common::RoundCommit commit_part;
  if (!drafter_) return;
  const auto df = df_use();
  Stage& L = st();
  std::vector<ze_command_list_handle_t> h;
  if (q().df_pending) h.push_back(std::exchange(q().df_pending, nullptr)->handle());
  if (rows)
    for (ze_command_list_handle_t x : take_rows_projection()) h.push_back(x);
  if (h.empty()) return;
  L.queue.execute(uint32_t(h.size()), h.data(), &L.fence);
  L.fence.wait();
}

void Qwen4ExpEngine::empty_ring() {
  const auto df = df_use();
  flush_projection();
  drafter_->reset(st().imm);
}

std::vector<ze_command_list_handle_t> Qwen4ExpEngine::take_rows_projection() {
  const std::unique_lock df(df_mu_);
  std::vector<ze_command_list_handle_t> h;
  if (rows_commits_.empty()) return h;
  if (held_.on_cards()) draft_end();   // the projection's table is one
  for (l0::CmdList* l : drafter_->rows_projection(rows_commits_)) h.push_back(l->handle());
  rows_commits_.clear();
  return h;
}

void Qwen4ExpEngine::drop_rows_commits() {
  std::erase_if(rows_commits_, [&](const TapDrafter::RowsCommit& c) { return c.slot == q().index; });
}

void Qwen4ExpEngine::mtp_step1() {
  if (drafter_) {   // verify(0) + commit(0) at every pos: the projection in commit keeps the ring filled
    verify(0);
    commit(0, verify_ids()[0]);
    return;
  }
  if (pos() == 0) {
    // No R_{-1}: the plain list, which reads and writes gdn_state (no committed rows at pos 0 - reset() and
    // load_state() both leave none), then its pre-mixer H (the final mixer's combine materialised it in b.H) into hh
    // row 0.
    step_once();
    Stage& L = st();
    L.imm.copy(q().mtp->hh_row(0), L.buffers.H.ptr(), size_t(model_.desc.hc_n()) * 2);
    return;
  }
  verify(0);
  commit(0, verify_ids()[0]);
}

void Qwen4ExpEngine::flush_gdn() {
  const common::RoundCommit commit_part;
  flush_commit();
  if (!spec_on() || (st().ctl->gdn_pend & 0xFFu) == 0) return;
  Stage& s = st();
  const uint32_t n = s.ctl->n_active;
  s.ctl->n_active = 0;   // the flush list replays and stores only
  s.queue.execute(s.flush->list, &s.fence);
  s.fence.wait();
  s.ctl->gdn_pend &= ~0xFFu;
  s.ctl->n_active = n;
}

void Qwen4ExpEngine::read_logits_into(float* host, uint32_t rows) {
  if (rows == 0 || rows > st().buffers.rows)
    throw std::out_of_range("read_logits_into: " + std::to_string(rows) + " rows");
  if (q().rows_at != kNoRows) {   // the request's rows of the last verify_rows' list
    Stage& L = *row_set(q().rows_g).st;
    if (q().rows_at + rows > L.buffers.rows) throw std::out_of_range("read_logits_into: " + std::to_string(rows) + " rows");
    const uint8_t* const from = static_cast<uint8_t*>(L.buffers.logits.ptr()) + size_t(q().rows_at) * model_.desc.vocab * 4;
    if (draft_shut()) gate_->read(0, host, from, size_t(rows) * model_.desc.vocab * 4);
    else L.imm.copy(host, from, size_t(rows) * model_.desc.vocab * 4);
    return;
  }
  Stage& s = st();
  if (draft_shut()) gate_->read(0, host, s.buffers.logits.ptr(), size_t(rows) * model_.desc.vocab * 4);
  else s.imm.copy(host, s.buffers.logits.ptr(), size_t(rows) * model_.desc.vocab * 4);
}

uint32_t Qwen4ExpEngine::top_logits_width(uint32_t vocab_used) const {
  const Qwen4ExpBuffers& b = st().buffers;
  return !top_variant_.empty() && vocab_used == model_.desc.vocab_used &&
                 TopLogits::scratch_bytes(model_.desc.vocab, b.rows) <= b.attn_part.size()
             ? kTopLogits
             : 0;
}

void Qwen4ExpEngine::read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows) {
  if (top_variant_.empty()) throw std::logic_error("read_top_logits_into: no candidate binary at this vocabulary");
  // read_logits_into's rows: the request's rows of the last verify_rows' list, else its own
  const bool shared = q().rows_at != kNoRows;
  Stage& s = shared ? *row_set(q().rows_g).st : st();
  const uint32_t r0 = shared ? q().rows_at : 0;
  if (rows == 0 || r0 + rows > s.buffers.rows ||
      TopLogits::scratch_bytes(model_.desc.vocab, rows) > s.buffers.attn_part.size())
    throw std::out_of_range("read_top_logits_into: " + std::to_string(rows) + " rows");
  s.top->read(s.imm, static_cast<uint8_t*>(s.buffers.logits.ptr()) + size_t(r0) * model_.desc.vocab * 4, rows,
              s.buffers.attn_part.ptr(), 0, ids, logits, kTopLogits);
}

bool Qwen4ExpEngine::read_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
  if (top_variant_.empty() || !rows_built()) return false;
  // each step row's row in its row set's list (rows_runs_ back to back), then one read a set of its rows [lo, hi)
  struct Part {
    uint32_t lo = ~0u, hi = 0;
  };
  std::array<Part, kAllRows + 1> part;
  std::vector<std::pair<uint32_t, uint32_t>> at(n);   // (set, row in it)
  uint32_t row = 0;
  for (const Run& r : rows_runs_) {
    const Seq& o = *seqs_.at(r.slot);
    for (uint32_t j = 0; j <= r.k; ++j, ++row) {
      if (row < r0 || row >= r0 + n) continue;
      if (o.rows_at == kNoRows) return false;   // the request verified on its own list
      at[row - r0] = {o.rows_g, o.rows_at + j};
      Part& p = part[o.rows_g];
      p.lo = std::min(p.lo, o.rows_at + j);
      p.hi = std::max(p.hi, o.rows_at + j + 1);
    }
  }
  if (n == 0 || row < r0 + n)
    throw std::out_of_range("read_rows_top_logits_into: rows " + std::to_string(r0) + " + " + std::to_string(n));
  for (uint32_t g = 0; g <= kAllRows; ++g) {
    const Part& p = part[g];
    if (p.hi == 0) continue;
    Stage& s = *row_set(g).st;
    if (p.hi > s.buffers.rows || TopLogits::scratch_bytes(model_.desc.vocab, p.hi - p.lo) > s.buffers.attn_part.size())
      return false;
  }
  for (uint32_t g = 0; g <= kAllRows; ++g) {
    const Part& p = part[g];
    if (p.hi == 0) continue;
    Stage& s = *row_set(g).st;
    const uint32_t rows = p.hi - p.lo;
    std::vector<uint32_t> all_ids(size_t(rows) * kTopLogits);
    std::vector<float> all_logits(all_ids.size());
    if (s.step_top.has(p.hi))
      s.step_top.take(*s.top, p.lo, rows, 0, all_ids.data(), all_logits.data(), kTopLogits);
    else
      s.top->read(s.imm, static_cast<uint8_t*>(s.buffers.logits.ptr()) + size_t(p.lo) * model_.desc.vocab * 4, rows,
                  s.buffers.attn_part.ptr(), 0, all_ids.data(), all_logits.data(), kTopLogits);
    for (uint32_t m = 0; m < n; ++m) {
      if (at[m].first != g) continue;
      const size_t i = size_t(at[m].second - p.lo) * kTopLogits;
      std::copy_n(all_ids.data() + i, kTopLogits, ids + size_t(m) * kTopLogits);
      std::copy_n(all_logits.data() + i, kTopLogits, logits + size_t(m) * kTopLogits);
    }
  }
  return true;
}

void Qwen4ExpEngine::read_draft_top_logits_into(uint32_t* ids, float* logits, uint32_t i) {
  require_mtp("read_draft_top_logits_into");
  if (top_variant_.empty()) throw std::logic_error("read_draft_top_logits_into: no candidate binary at this vocabulary");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_top_logits_into: draft " + std::to_string(i));
  Stage& s = st();
  s.top->read(s.imm, static_cast<const uint8_t*>(q().mtp->logits.ptr()) + size_t(i) * model_.desc.vocab * 4, 1,
              s.buffers.attn_part.ptr(), 0, ids, logits, kTopLogits);
}

void Qwen4ExpEngine::read_draft_logits_into(float* host, uint32_t i) {
  require_mtp("read_draft_logits_into");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_logits_into: draft " + std::to_string(i));
  st().imm.copy(host, static_cast<const uint8_t*>(q().mtp->logits.ptr()) +
                                                    size_t(i) * model_.desc.vocab * 4,
                                        size_t(model_.desc.vocab) * 4);
}

float* Qwen4ExpEngine::host_rows(size_t floats) {
  std::unique_ptr<l0::Mem>& rows = q().host_rows;
  if (!rows || rows->size() < floats * 4)
    rows = std::make_unique<l0::Mem>(st().ctx, l0::MemKind::Host, floats * 4);
  return rows->as<float>();
}

std::vector<uint32_t> Qwen4ExpEngine::read_verify_routes() {
  require_spec("read_verify_routes");
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t M = q().last_verify_m;
  if (M == 0) throw std::runtime_error("read_verify_routes before the first verify");
  std::vector<uint32_t> v(size_t(d.layers) * M * kRouteWords);
  for (uint32_t l = 0; l < d.layers; ++l) {
    Stage& s = st();
    s.imm.copy(v.data() + size_t(l) * M * kRouteWords,
               static_cast<const uint8_t*>(s.buffers.routes.ptr()) + s.buffers.route_off(l), size_t(M) * kRouteWords * 4);
  }
  return v;
}

std::vector<uint32_t> Qwen4ExpEngine::read_verify_selection(uint32_t layer, uint32_t r) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer))
    throw std::out_of_range("read_verify_selection: layer " + std::to_string(layer) + " is not a QSA layer");
  Stage& s = st();
  if (r >= s.buffers.rows) throw std::out_of_range("read_verify_selection: row " + std::to_string(r));
  std::vector<uint32_t> row(kListRow);
  s.imm.copy(row.data(),
             static_cast<const uint8_t*>(s.buffers.list.ptr()) + s.buffers.list_off(d.qsa_before(layer)) +
                 size_t(r) * kListRow * 4,
             size_t(kListRow) * 4);
  const uint32_t c = std::min(row[kCountWord], kListMax);
  std::vector<uint32_t> out(row.begin(), row.begin() + c);
  out.push_back(row[kCountWord]);
  return out;
}

std::vector<float> Qwen4ExpEngine::read_gdn_state(uint32_t layer) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || d.is_qsa(layer)) throw std::out_of_range("read_gdn_state: layer " + std::to_string(layer));
  settle_all("read_gdn_state");
  flush_gdn();
  Stage& s = st();
  std::vector<float> v(gdn_state_bytes_per_layer(d) / 4);
  s.imm.copy(v.data(), s.buffers.gdn_state_layer(layer), v.size() * 4);
  return v;
}

std::vector<uint32_t> Qwen4ExpEngine::read_draft_routes(uint32_t i) {
  require_mtp("read_draft_routes");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_routes: draft " + std::to_string(i));
  std::vector<uint32_t> v(kRouteWords);
  st().imm.copy(v.data(), static_cast<const uint8_t*>(q().mtp->routes.ptr()) + size_t(i) * kRouteWords * 4,
                                        size_t(kRouteWords) * 4);
  return v;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_R() {
  require_mtp("read_mtp_R");
  std::vector<uint16_t> v(model_.desc.hc_n());
  st().imm.copy(v.data(), q().mtp->hh_row(0), v.size() * 2);
  return v;
}

void Qwen4ExpEngine::write_mtp_R(const std::vector<uint16_t>& R) {
  require_mtp("write_mtp_R");
  if (R.size() != model_.desc.hc_n()) throw std::invalid_argument("write_mtp_R: R is not [10240]");
  st().imm.copy(q().mtp->hh_row(0), R.data(), R.size() * 2);
}

std::vector<uint16_t> Qwen4ExpEngine::read_draft_H() {
  require_mtp("read_draft_H");
  Stage& s = st();
  std::vector<uint16_t> v(model_.desc.hc_n());
  s.imm.copy(v.data(), s.buffers.H.ptr(), v.size() * 2);
  return v;
}

size_t Qwen4ExpEngine::verify_list_launches(uint32_t M) const {
  require_spec("verify_list_launches");
  if (M == 0 || M > (eight_ ? kDfRows : kVerifyRows))
    throw std::out_of_range("verify_list_launches: M " + std::to_string(M));
  const bool cpu_on = q().cpu && q().cpu->on(M);
  if (M <= kVerifyRows) return (cpu_on ? st().verify_cpu[M - 1] : st().verify[M - 1]).kernel_count;
  return (cpu_on ? st().eight_cpu[M - kVerifyRows - 1] : st().eight[M - kVerifyRows - 1]).kernel_count;
}
size_t Qwen4ExpEngine::draft_list_launches(uint32_t i) const {
  require_mtp("draft_list_launches");
  return st().drafts.at(i).kernel_count;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_kv(uint32_t first, uint32_t count, bool v) {
  require_mtp("read_mtp_kv");
  if (size_t(first) + count > max_len_) throw std::out_of_range("read_mtp_kv: past max_len");
  const size_t row = kv_row_bytes(model_.desc);
  std::vector<uint16_t> out(size_t(count) * row / 2);
  read_positions(v ? q().mtp->v() : q().mtp->k(), row, kKvPage, first, count, out.data());
  return out;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_idx_keys(uint32_t first_block, uint32_t count) {
  require_mtp("read_mtp_idx_keys");
  const model::Qwen4ExpDesc& d = model_.desc;
  if (size_t(first_block) + count > max_len_ / d.idx_compress) throw std::out_of_range("read_mtp_idx_keys: past max_len");
  std::vector<uint16_t> out(size_t(count) * idx_key_slot_bytes(d) / 2);
  read_positions(q().mtp->keys(), idx_key_slot_bytes(d), kKvPage / d.idx_compress,
                 first_block, count, out.data());
  return out;
}

}  // namespace runtime::qwen4exp
