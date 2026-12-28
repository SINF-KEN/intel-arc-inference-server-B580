#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <initializer_list>
#include <optional>
#include <unordered_map>
#include <vector>

#include "common/chrome_trace.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/gpu_trace.h"
#include "l0/memory.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/queue.h"
#include "model/qwen4exp.h"
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/qwen4exp/qwen4exp_buffers.h"
#include "runtime/qwen4exp/qwen4exp_capture.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/tp_protocol.h"

// Qwen4ExpTpEngine's card (qwen4exp_tp_engine.cc), in a header of its own so the prefill half
// (qwen4exp_tp_prefill.cc, b70_qwen4exp_prefill) reaches the card's buffers, queue and Control.
namespace runtime::qwen4exp {

// One card: its descriptor (the buffers keep a reference to it, so it is declared first), buffers, queue, crossing.
// With the MTP head (`mtp`): the verify rows (kWideRows: the 16-row list's too) and GDN pending rows, the MoE's slots at
// kVerifyRows rows, the 16-row list's own crossings (`_w`); the head's card (`head`) sizes its decode scratch at one
// card's widths (the head's layer runs whole there). `rows`: the verify rows and the wide crossings' landing rows
// (kTpRows: the row card of the list over five to eight requests).
struct Qwen4ExpTpEngine::Card {
  Card(l0::Context& c, const model::Qwen4ExpDesc& one, uint32_t rank, uint32_t max_len, bool mtp = false,
       bool head = false, uint32_t rows = kWideRows)
      : ctx(c),
        desc(model::q4_tp_card(one, rank)),
        buffers(c, desc, model::Q4Placement::one(desc), 0, max_len, mtp, head ? &one : nullptr, rows,
                l0::MemKind::Device),
        queue(c),
        fence(queue),
        imm(l0::CmdList::immediate(c)),
        ctl_host(c, l0::MemKind::Host, sizeof(Control)),
        ctl(ctl_host.as<Control>()),
        lo(tp_out_layout(one)),
        lm(tp_moe_layout(one)),
        land_o(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).land_o, 4096),
        land_m(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).land_m, 4096),
        ctr_so(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).ctr_so),
        ctr_fo(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).ctr_fo),
        ctr_sm(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).ctr_sm),
        ctr_fm(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).ctr_fm),
        slots(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).slots),
        state(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).state),
        state_host(c, l0::MemKind::Host, tp_card_sizes(one, mtp, false).state),
        ctl_in(l0::CmdList::regular(c)),
        ctl_out(l0::CmdList::regular(c)),
        held_in(l0::CmdList::regular(c)),
        held_out(l0::CmdList::regular(c)) {
    // every list runs between these two: the host's Control in, then the device's Control and crossing state out
    ctl_in.copy(buffers.control.ptr(), ctl_host.ptr(), sizeof(Control));
    ctl_in.close();
    ctl_out.copy(ctl_host.ptr(), buffers.control.ptr(), sizeof(Control));
    ctl_out.copy(state_host.ptr(), state.ptr(), state.size());
    ctl_out.close();
    held_in.copy(buffers.control.ptr(), ctl_host.ptr(), sizeof(Control));
    held_in.close();
    held_out.copy(ctl_host.ptr(), buffers.control.ptr(), sizeof(Control));
    held_out.close();
    if (mtp) {
      const TpCardSizes s = tp_card_sizes(one, mtp, false, rows);
      land_ow = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.land_ow, 4096);
      land_mw = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.land_mw, 4096);
      ctr_sow = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.ctr_sow);
      ctr_fow = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.ctr_fow);
      ctr_smw = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.ctr_smw);
      ctr_fmw = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.ctr_fmw);
    }
    if (const size_t n = tp_card_sizes(one, mtp, false).rot_box)
      rot_box = std::make_unique<l0::Mem>(c, l0::MemKind::Device, n, 4096);
    if (common::chrome_trace::enabled()) trace_anchor = std::make_unique<l0::GpuClockAnchor>(c);
  }
  l0::Context& ctx;
  const model::Qwen4ExpDesc desc;
  Qwen4ExpBuffers buffers;
  l0::Queue queue;
  l0::Fence fence;
  mutable l0::CmdList imm;
  // The Control the host reads and writes: host memory, copied into buffers.control (device memory) at the start of
  // every list this card runs and back at its end (run()) - the host never touches a page the device holds, so no
  // Shared page migrates between a step's lists.
  [[=gs::Outside("host memory: the host's copy of the card's Control")]] l0::Mem ctl_host;
  Control* ctl;
  tp::Layout lo, lm;   // out_proj / o_proj's crossing, the MoE's (a dense model: its down's, out_proj's layout)
  l0::Mem land_o, land_m, ctr_so, ctr_fo, ctr_sm, ctr_fm, slots, state;
  [[=gs::Outside("host memory: the crossing state words as the last list left them")]] l0::Mem state_host;
  l0::CmdList ctl_in, ctl_out;   // the two copies run() puts around a list
  // the Control's two copies around the draft submitted behind a verify, whose own submission holds the two above
  l0::CmdList held_in, held_out;
  std::optional<l0::Fence> held_fence;   // a row card's: that draft's submission
  // the wide-form lists' crossings (mtp: the head or the drafter)
  std::unique_ptr<l0::Mem> land_ow, land_mw, ctr_sow, ctr_fow, ctr_smw, ctr_fmw;
  std::unique_ptr<l0::Mem> rot_box;   // an int3 layer's SwiGLU rotation mailbox (Q4TpBinding::rot_box)
  TpLink link, moe;
  TpLink link_w, moe_w;     // the wide-form lists'
  Q4TpBinding binding;
  Q4TpBinding binding_w;    // binding with the wide-form lists' crossings
  std::optional<CapturedStep> step;
  bool pending = false;
  // Optional hardware GPU timestamp events for Chrome DevTools traces (allocated only when B70_CHROME_TRACE is set).
  struct TraceList {
    std::unique_ptr<ProfileEvents> prof;
    std::vector<std::string> labels;
  };
  std::unique_ptr<l0::GpuClockAnchor> trace_anchor;
  std::unordered_map<ze_command_list_handle_t, TraceList> trace_profs;
  TraceList* begin_trace(const CapturedStep& step) {
    TraceList* trace = trace_prof_for(step.list.handle());
    return trace && reset_trace_prof(trace) ? trace : nullptr;
  }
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
        common::chrome_trace::complete(common::chrome_trace::kPidGpu, trace_anchor->gpu_tid(), cat, tl->labels[i], s_us,
                                       d_us);
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "chrome_trace: timestamp query failed: %s\n", e.what());
    }
  }
  // the MTP head: the verify lists at M = 1..kVerifyRows and the draft steps (the head's card: spec
  // the tp step on its half of the head; the other card: its half of the head over the peer's row, into dctl)
  std::vector<CapturedStep> verify, drafts;
  // the plain and verify lists with the CPU's hand-offs (CpuExperts::on(M) picks them per step)
  std::optional<CapturedStep> step_cpu;
  std::vector<CapturedStep> verify_cpu;
  std::optional<CapturedStep> flush;   // the GDN flush list (the committed rows into the state)
  std::unique_ptr<TopLogits> top;      // read_top_logits_into's kernels (make_top, at load)
  // the verify rows' candidate reads, asynchronous: both cards' started before either is waited on
  std::optional<l0::CmdList> top_list;
  StepTopLogits step_top;   // a row card's: Qwen4ExpTpEngine::rows_top
  // the candidate kernels for logits rows of `n` built and launched once on each list they run on (TopLogits::warm)
  void make_top(const std::string& variant, uint32_t n) {
    top = std::make_unique<TopLogits>(ctx, variant, n);
    top_list.emplace(l0::CmdList::immediate_async(ctx));
    top->warm(imm, buffers.logits.ptr(), buffers.attn_part.ptr(), buffers.attn_part.size());
    top->warm(*top_list, buffers.logits.ptr(), buffers.attn_part.ptr(), buffers.attn_part.size());
  }
  std::unique_ptr<l0::Mem> dctl;   // runtime::Control, shared: the card without the head's draft winner
  // the 16-row list, the 8-row ones (M = 5..8: eight[M - 5]) and their commit list, and the host Controls the commit
  // list reads (the main model's; the head's on its card)
  std::optional<CapturedStep> wide, wide_cpu, wide_commit;   // wide_cpu: with the CPU's hand-offs
  std::vector<CapturedStep> eight, eight_cpu;
  [[=gs::Outside("host memory: the commit list's Controls, outside the device plan")]] std::unique_ptr<l0::Mem> commit_ctl;
  [[=gs::Outside("host memory: the commit list's Controls, outside the device plan")]] std::unique_ptr<l0::Mem> commit_hctl;

  // every allocation above of TpCardSizes' names (memory_line's), and reset's zeroing of the zero_on_reset ones.
  size_t own_bytes() const { return gs::buffer_bytes<l0::Mem, TpCardSizes>(*this); }
  void zero_own() {
    gs::zero<l0::Mem, TpCardSizes>(*this, [&](l0::Mem& m) {
      if (m.kind() == l0::MemKind::Shared)
        std::memset(m.ptr(), 0, m.size());
      else
        imm.fill(m.ptr(), 0u, m.size());
    });
    std::memset(ctl_host.ptr(), 0, ctl_host.size());   // buffers.zero zeroed the device's
    std::memset(state_host.ptr(), 0, state_host.size());
  }
  // `lists` on the card's queue between ctl_in and ctl_out, one submission (signals fence).
  void run(std::initializer_list<ze_command_list_handle_t> lists) {
    std::vector<ze_command_list_handle_t> h{ctl_in.handle()};
    h.insert(h.end(), lists);
    h.push_back(ctl_out.handle());
    queue.execute(uint32_t(h.size()), h.data(), &fence);
  }
};

}  // namespace runtime::qwen4exp
