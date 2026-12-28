#pragma once
// TpEngine::Card's definition, shared by runtime/tp_engine.cc (the decode half, b70_runtime) and
// runtime/prefill/tp_prefill.cc (the prefill half, b70_prefill_host). Internal to the two; nothing else includes it.
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/queue.h"
#include "runtime/tp_engine.h"
#include "runtime/buffers.h"
#include "runtime/tp_plan.h"   // TpCardSizes

namespace runtime {

// One card's half (Engine's members for one device) and its crossing buffers.
struct TpEngine::Card {
  // `wide_seqs`: the sequences of an engine with the 16- and 32-row lists (0: none) - their landing and counters, the
  // folded row and the decode scratch at their rows (1: one sequence's 16-row tap list - the landing and folded row
  // alone, the scratch's 16 rows); `pend_seqs`: with a proposer every sequence's pending delta-net
  // rows (0: none).
  Card(l0::Context& c, loader::LoadedModel m, uint32_t max_len, KvCache kv, const tp::Layout& L, bool folded,
       bool tap_on, uint32_t wide_seqs = 0, uint32_t pend_seqs = 0)
      : ctx(c),
        model(std::move(m)),
        persist(c, max_len, *model.desc, kv, l0::MemKind::Device),
        scratch(c, max_len, *model.desc, wide_seqs > 1 ? DecodeScratchDims::kDeepM : DecodeScratchDims::kWideM),
        buffers(persist, scratch),
        queue(c),
        fence(queue),
        imm(l0::CmdList::immediate(c)),
        ctl_host(c, l0::MemKind::Host, sizeof(Control)),
        ctl(ctl_host.as<Control>()),
        land(c, l0::MemKind::Device, sizes(L, folded, tap_on).land, 4096),
        send_ctr(c, l0::MemKind::Device, sizes(L, folded, tap_on).send_ctr),
        fold_ctr(c, l0::MemKind::Device, sizes(L, folded, tap_on).fold_ctr),
        state(c, l0::MemKind::Device, sizes(L, folded, tap_on).state),
        state_host(c, l0::MemKind::Host, sizes(L, folded, tap_on).state),
        own(folded ? std::make_unique<l0::Mem>(c, l0::MemKind::Device, sizes(L, folded, tap_on, wide_seqs).own)
                   : nullptr),
        tap(tap_on ? std::make_unique<l0::Mem>(c, l0::MemKind::Device, sizes(L, folded, tap_on).tap) : nullptr),
        land_w(wide_seqs ? std::make_unique<l0::Mem>(c, l0::MemKind::Device, sizes(L, folded, tap_on, wide_seqs).land_w,
                                                     4096)
                         : nullptr),
        send_ctr_w(wide_seqs ? std::make_unique<l0::Mem>(c, l0::MemKind::Device,
                                                         sizes(L, folded, tap_on, wide_seqs).send_ctr_w)
                             : nullptr),
        fold_ctr_w(wide_seqs ? std::make_unique<l0::Mem>(c, l0::MemKind::Device,
                                                         sizes(L, folded, tap_on, wide_seqs).fold_ctr_w)
                             : nullptr),
        gdn_pend(pend_seqs ? std::make_unique<l0::Mem>(c, l0::MemKind::Device,
                                                       sizes(L, folded, tap_on, wide_seqs, pend_seqs).gdn_pend)
                           : nullptr),
        far_rows(sizes(L, folded, tap_on).far_rows
                     ? std::make_unique<l0::Mem>(c, l0::MemKind::Device, sizes(L, folded, tap_on).far_rows)
                     : nullptr),
        ctl_in(l0::CmdList::regular(c)),
        ctl_out(l0::CmdList::regular(c)),
        held_in(l0::CmdList::regular(c)),
        held_out(l0::CmdList::regular(c)) {
    // every list runs between these two: the host's Control in, then the device's Control and crossing state out
    std::memset(ctl_host.ptr(), 0, ctl_host.size());
    std::memset(state_host.ptr(), 0, state_host.size());
    ctl_in.copy(persist.control.ptr(), ctl_host.ptr(), sizeof(Control));
    ctl_in.close();
    ctl_out.copy(ctl_host.ptr(), persist.control.ptr(), sizeof(Control));
    ctl_out.copy(state_host.ptr(), state.ptr(), state.size());
    ctl_out.close();
    held_in.copy(persist.control.ptr(), ctl_host.ptr(), sizeof(Control));
    held_in.close();
    held_out.copy(state_host.ptr(), state.ptr(), state.size());
    held_out.close();
  }
  // the card's own allocations' sizes (TpCardSizes, runtime/tp_plan.h).
  TpCardSizes sizes(const tp::Layout& L, bool folded, bool tap_on, uint32_t wide_seqs = 0, uint32_t pend_seqs = 0) const {
    return tp_card_sizes(*model.desc, L, folded, tap_on, wide_seqs, pend_seqs, persist.kv_k.size());
  }
  l0::Context& ctx;
  loader::LoadedModel model;
  // Declaration order is construction order: `buffers` binds references into the two above it (Engine's rule).
  PersistentBuffers persist;
  DecodeScratch scratch;
  DecodeBuffers buffers;
  l0::Queue queue;
  l0::Fence fence;
  mutable l0::CmdList imm;
  // The Control the host reads and writes: host memory, copied into persist.control (device memory) at the start of
  // every list the card runs and back at its end (run()) - no Shared page migrates between a step's lists (Flash-Next
  // tp's form). The prompt pass's head writes it directly.
  [[=gs::Outside("host memory: the host's copy of the card's Control")]] l0::Mem ctl_host;
  Control* ctl;
  l0::Mem land;                    // written by the OTHER card's tp_send, read by this card's tp_res_fold
  l0::Mem send_ctr, fold_ctr;      // this card's call counters (device, advanced by its kernels)
  l0::Mem state;                   // the first failure (device), read after the fence from state_host
  [[=gs::Outside("host memory: the crossing state words as the last list left them")]] l0::Mem state_host;
  std::unique_ptr<l0::Mem> own;    // folded: this card's folded row
  std::unique_ptr<l0::Mem> tap;    // debug_resid
  // the 16- and 32-row lists' landing (the other card's tp_send writes it) and counters, null without those lists;
  // every sequence's pending delta-net rows (sequence q at q x two parities), null without a proposer.
  std::unique_ptr<l0::Mem> land_w, send_ctr_w, fold_ctr_w, gdn_pend;
  // The step between the host and KV rows past kCopyRowsReach (TpEngine::copy_in, copy_out); null below it.
  std::unique_ptr<l0::Mem> far_rows;
  l0::CmdList ctl_in, ctl_out;     // the two copies run() puts around a submission
  // the same around the draft submitted behind a row step, whose own two are still in flight then: the Control in (one
  // request's draft lists read it, no list over several does), the crossing state out; and that submission's fence
  l0::CmdList held_in, held_out;
  std::optional<l0::Fence> held_fence;
  std::unique_ptr<TopLogits> top;  // read_top_logits_into's kernels (made and warmed at load)
  StepTopLogits step_top;   // TpEngine::rows_top
  std::optional<l0::CmdList> top_list;   // their verify rows' reads, asynchronous: both cards' started, then waited
  // the link every list is captured with (kept for deep lists) and the 16- and 32-row lists' (their landing and
  // counters), the MTP head's buffers (null without the head; with several slots every slot's head states and hh
  // rows, MtpDims::tp_sizes' `seqs`).
  TpLink link, link_w;
  std::unique_ptr<MtpBuffers> mtp;
  // several slots: their further states, rings, Controls, row tables and the page table (SlotDims::sizes).
  std::unique_ptr<SlotBuffers> slot_bufs;

  // every allocation above of TpCardSizes' names (the crossing, the tap).
  size_t bytes() const { return gs::buffer_bytes<l0::Mem, TpCardSizes>(*this); }
  // Every zero_on_reset one: the crossing's landing, counters and state words; `whole` false (a slot reset of
  // several) leaves slot 0's host Control.
  void zero(bool whole = true) {
    gs::zero<l0::Mem, TpCardSizes>(*this, [&](l0::Mem& m) {
      if (m.kind() == l0::MemKind::Shared)
        std::memset(m.ptr(), 0, m.size());
      else
        imm.fill(m.ptr(), 0u, m.size());
    });
    if (whole) std::memset(ctl_host.ptr(), 0, ctl_host.size());   // the next list copies it over the device's
    std::memset(state_host.ptr(), 0, state_host.size());
  }
  // `lists` on the card's queue between ctl_in and ctl_out, one submission (signals fence).
  template <class Lists> void run(const Lists& lists) {
    std::vector<ze_command_list_handle_t> h{ctl_in.handle()};
    h.insert(h.end(), lists.begin(), lists.end());
    h.push_back(ctl_out.handle());
    queue.execute(uint32_t(h.size()), h.data(), &fence);
  }
};


}  // namespace runtime
