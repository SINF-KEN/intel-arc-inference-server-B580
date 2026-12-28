// probe_hand_off: what one card's wait for the other costs, by an event in host memory (how the prompt pass on two cards
// hands rows over) and by a flag in the waiting card's own memory (zexCommandListAppendWaitOnMemory).
//   hand-off    1,000 round trips of 64 bytes: compute list, copy list, the other card's compute list and back;
//               us a hand-off (half a round trip)
//   late wait   1,000 waits, each before an empty launch, for something that is there already; us a wait more than the
//               launches alone. This is a wait for rows that arrived earlier
// each alone and while both cards' copy engines move 64 MB blocks to the other card.
// Run under the box lock: tools/gpu_lock.sh box -- timeout 300 build/tools/probe/probe_hand_off
#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/error.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/sync_event.h"

namespace {
// the driver's extension calls (its header is not part of the loader's package)
struct WaitDesc { uint32_t action, scope; };
struct WriteDesc { uint32_t scope; };
constexpr uint32_t kAtLeast = 1u << 3;
using WaitFn = ze_result_t (*)(ze_command_list_handle_t, WaitDesc*, void*, uint32_t, ze_event_handle_t);
using WriteFn = ze_result_t (*)(ze_command_list_handle_t, WriteDesc*, void*, uint64_t);
WaitFn wait_mem;
WriteFn write_mem;
void flag_wait(ze_command_list_handle_t l, void* p, uint32_t v) { WaitDesc d{kAtLeast, 0}; ZE_CHECK(wait_mem(l, &d, p, v, nullptr)); }
void flag_write(ze_command_list_handle_t l, void* p, uint32_t v) { WriteDesc d{0}; ZE_CHECK(write_mem(l, &d, p, v)); }

constexpr uint32_t kN = 1000;
constexpr size_t kBlock = size_t(64) << 20;
struct Card {
  l0::Context& ctx;
  l0::CmdList cc = l0::CmdList::immediate_async(ctx), bcs = l0::CmdList::immediate_copy(ctx);
  l0::Mem flags{ctx, l0::MemKind::Device, 4096}, out{ctx, l0::MemKind::Device, kBlock}, in{ctx, l0::MemKind::Device, kBlock};
  l0::Mem word_out{ctx, l0::MemKind::Device, 64}, ts{ctx, l0::MemKind::Host, 4096};
  l0::Module noop{ctx, kernels::path("noop")};
  l0::Kernel k{noop, "noop"};
  double us = 0;
  uint64_t mask = ctx.props().timestampValidBits >= 64 ? ~0ull : (1ull << ctx.props().timestampValidBits) - 1;
  explicit Card(l0::Context& c) : ctx(c) {
    ze_device_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    ZE_CHECK(zeDeviceGetProperties(c.device(), &p));
    us = 1e6 / double(p.timerResolution);
    k.group_size(16);
    k.arg_ptr(0, word_out.ptr());
  }
  void stamp(int i) { ZE_CHECK(zeCommandListAppendWriteGlobalTimestamp(cc.handle(), ts.as<uint64_t>() + i, nullptr, 0, nullptr)); }
  double span() { return double((ts.as<uint64_t>()[1] - ts.as<uint64_t>()[0]) & mask) * us; }
};
void clear(Card& c) { c.cc.fill(c.flags.ptr(), 0, 4096); c.cc.host_synchronize(); }
// flag words of a card, 64 bytes apart: 0 rows are here (the peer writes it), 1 rows are ready to go
void* word(Card& c, int i) { return c.flags.as<uint8_t>() + 64 * i; }
}  // namespace

int main() {
  l0::Context c0(0u);
  l0::Context c1(c0, 1);
  if (!c0.can_access_peer(c1) || !c1.can_access_peer(c0)) { std::puts("the cards do not reach each other's memory"); return 77; }
  if (zeDriverGetExtensionFunctionAddress(c0.driver(), "zexCommandListAppendWaitOnMemory", reinterpret_cast<void**>(&wait_mem)) != ZE_RESULT_SUCCESS ||
      zeDriverGetExtensionFunctionAddress(c0.driver(), "zexCommandListAppendWriteToMemory", reinterpret_cast<void**>(&write_mem)) != ZE_RESULT_SUCCESS) {
    std::puts("the driver has no wait on memory");
    return 77;
  }
  Card a(c0), b(c1);
  Card* card[2] = {&a, &b};
  ZE_CHECK(zeContextMakeMemoryResident(c0.handle(), c0.device(), b.flags.ptr(), 4096));
  ZE_CHECK(zeContextMakeMemoryResident(c1.handle(), c1.device(), a.flags.ptr(), 4096));
  l0::SyncEventPool ev(c0, {&c0, &c1}, 4 * kN + 1);
  const uint32_t gate = 4 * kN;
  enum { Event, Flag, Both };
  const char* name[] = {"event in host memory", "flag for the rows, event on the card", "flags for both"};

  std::puts("| hand-off, us | alone |\n|---|---|");
  for (int form : {Event, Flag, Both, Event, Flag, Both}) {
    for (uint32_t i = 0; i <= gate; ++i) ev.host_reset(i);
    clear(a); clear(b);
    a.cc.wait_event(ev.handle(gate));
    a.stamp(0);
    for (uint32_t i = 0; i < kN; ++i) {
      for (int s = 0; s < 2; ++s) {   // s sends to 1 - s, which goes on when they are there
        Card &x = *card[s], &y = *card[1 - s];
        const ze_event_handle_t ready = ev.handle(4 * i + 2 * s), sent = ev.handle(4 * i + 2 * s + 1);
        if (form == Both) flag_write(x.cc.handle(), word(x, 1), i + 1), flag_wait(x.bcs.handle(), word(x, 1), i + 1);
        else x.cc.barrier_signal(ready), x.bcs.wait_event(ready);
        ZE_CHECK(zeCommandListAppendMemoryCopy(x.bcs.handle(), y.in.ptr(), x.out.ptr(), 64, form == Event ? sent : nullptr, 0, nullptr));
        if (form == Event) y.cc.wait_event(sent);
        else flag_write(x.bcs.handle(), word(y, 0), i + 1), flag_wait(y.cc.handle(), word(y, 0), i + 1);
      }
    }
    a.stamp(1);
    ev.host_signal(gate);
    for (Card* c : card) c->cc.host_synchronize(), c->bcs.host_synchronize();
    std::printf("| %s | %.2f |\n", name[form], a.span() / (2 * kN));
  }

  std::puts("\n| wait for what is there, us | alone | both cards copying |\n|---|---|---|");
  for (int round = 0; round < 2; ++round) {
    double t[3][2];
    for (int busy = 0; busy < 2; ++busy)
      for (int form = 0; form < 3; ++form) {   // 0: the launches alone
        // the waits are appended before what they wait for is there: the driver drops a wait for an event it finds signalled
        for (uint32_t i = 0; i <= gate; ++i) ev.host_reset(i);
        clear(a);
        a.cc.wait_event(ev.handle(gate));
        if (busy) for (int i = 0; i < 24; ++i) for (int s = 0; s < 2; ++s) card[s]->bcs.copy(card[1 - s]->in.ptr(), card[s]->out.ptr(), kBlock);
        a.stamp(0);
        for (uint32_t i = 0; i < kN; ++i) {
          if (form == 1) a.cc.wait_event(ev.handle(i));
          if (form == 2) flag_wait(a.cc.handle(), word(a, 0), i + 1);
          a.cc.launch(a.k, 1);
        }
        a.stamp(1);
        for (uint32_t i = 0; i < kN; ++i) ev.host_signal(i);
        flag_write(b.cc.handle(), word(a, 0), kN);
        b.cc.host_synchronize();
        ev.host_signal(gate);
        a.cc.host_synchronize();
        const bool still = zeCommandListHostSynchronize(a.bcs.handle(), 0) == ZE_RESULT_NOT_READY;
        if (busy && !still) std::puts("the copies ended first: that reading is no copy's");
        for (Card* c : card) c->bcs.host_synchronize();
        t[form][busy] = a.span() / kN;
      }
    std::printf("| launches alone | %.2f | %.2f |\n", t[0][0], t[0][1]);
    for (int f : {1, 2}) std::printf("| %s | +%.2f | +%.2f |\n", f == 1 ? name[Event] : "flag in the card's memory", t[f][0] - t[0][0], t[f][1] - t[0][1]);
  }
}
