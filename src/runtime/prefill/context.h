#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/sync_event.h"

namespace l0 {
class Event;
}

namespace runtime::prefill {

// `Context` is host-side: the Level Zero immediate list, `launch`, `wait` and the launch
// counter. The commands run in the order they are appended, except inside a group() of a
// Groups::SideBySide context. Including l0/context.h and l0/kernel.h here costs no link
// dependency: the only members they touch (Context::handle(), Context::device(),
// Kernel::handle()) are inline.
struct KernelArg {
  const void* ptr;
  size_t size;
};

// **The pointer-argument trap, stated here because it is the one way this API
// can be silently wrong.** `zeKernelSetArgumentValue` copies `size` bytes FROM
// `ptr`, so a pointer argument must pass the *address of a pointer variable*,
// not the pointer. A helper that took `const void* p` by value and returned
// `{&p, sizeof p}` would return the address of its own dead parameter. `PtrArg`
// therefore holds the pointer VALUE in a temporary the caller creates, and
// `&value_` stays valid for the whole `launch(...)` call - every temporary in a
// full-expression lives until that expression ends, which is after `launch`
// returns. Call sites read like the kernel's signature:
//
//     cx.launch(k, gx, gy, 1, {PtrArg(a), PtrArg(b), arg_val(m_count)});
struct PtrArg {
  const void* value_;
  explicit PtrArg(const void* p) : value_(p) {}
  operator KernelArg() const { return KernelArg{&value_, sizeof(const void*)}; }
};

// A by-value scalar argument (uint32_t `M`, `pos`, `c_count`, …). Same
// lifetime rule: `v` is either a live variable or a temporary of the enclosing
// full-expression, and `launch` copies out of it before returning.
template <class T>
inline KernelArg arg_val(const T& v) {
  return KernelArg{&v, sizeof(T)};
}

class Context {
 public:
  struct LaunchMetrics {
    double gpu_ms = 0;
    double host_submit_ms = 0;
    size_t launches = 0;
    // B70_PREFILL_PROFILE=2 only: every launch's entry name and device ms, in launch order.
    std::vector<std::pair<std::string, double>> each;
    // with `each`: every launch's device start and end (ms of the device's kernel timer, which wraps), in launch order
    std::vector<std::pair<double, double>> span;
  };
  // InOrder: the list's in-order flag, and a group()'s launches run one after another like the rest. SideBySide: a list
  // without the flag, a barrier ahead of every command that has one before it outside its group. The barrier is an append
  // of its own, about 1.2 us of host time, so each engine takes the kind that measured faster (two cards, l0-int8, 32k:
  // Qwen4-35B-A3B +0.2 % side by side, Flash-Next -0.4 %; Qwen3.8-27B, whose pass has no groups, level).
  enum class Groups { InOrder, SideBySide };
  Context(ze_context_handle_t ze_ctx, ze_device_handle_t ze_dev, Groups groups = Groups::InOrder);
  explicit Context(l0::Context& c, Groups groups = Groups::InOrder) : Context(c.handle(), c.device(), groups) {}
  ~Context();
  Context(const Context&) = delete("owns card memory and Level Zero objects; pass it by reference");
  Context& operator=(const Context&) = delete("owns card memory and Level Zero objects; pass it by reference");

  void wait();
  // `args` as a span: a launch whose last argument is there or not (the `_MR` writers' rotary positions)
  void launch(ze_kernel_handle_t k, uint32_t gx, uint32_t gy, uint32_t gz,
              std::span<const KernelArg> args, l0::Event* signal = nullptr);
  void launch(ze_kernel_handle_t k, uint32_t gx, uint32_t gy, uint32_t gz,
              std::initializer_list<KernelArg> args, l0::Event* signal = nullptr) {
    launch(k, gx, gy, gz, std::span<const KernelArg>(args.begin(), args.size()), signal);
  }
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz,
              std::initializer_list<KernelArg> args, l0::Event* signal = nullptr) {
    launch(k, gx, gy, gz, std::span<const KernelArg>(args.begin(), args.size()), signal);
  }
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::span<const KernelArg> args,
              l0::Event* signal = nullptr);

  // The launches and copies `fn` appends run side by side (Groups::SideBySide): each waits for what was appended before
  // the group, none for another of the group, and what is appended after the group waits for all of them. `shared`: the
  // pointers more than one of them takes, which all of them only read or each reads and writes in rows of its own; a
  // pointer two launches take that is not among them throws (group_args.h), on either kind of list. Launches that each
  // fill the card gain nothing from it. A wait_event inside holds back the commands after it only. Not nested.
  template <class F>
  void group(std::initializer_list<const void*> shared, F&& fn) {
    group_begin(std::span<const void* const>(shared.begin(), shared.size()));
    const struct End {
      Context& cx;
      ~End() { cx.group_end(); }
    } end{*this};
    fn();
  }

  ze_context_handle_t ze_context() const;
  ze_device_handle_t ze_device() const;
  ze_command_list_handle_t l0_list() const;

  // the two-card prefill walks: appended
  // on the immediate list in order with the launches.
  //   copy       zeCommandListAppendMemoryCopy (the hand-off's rows, a block-end shadow)
  //   signal     a barrier that signals `e` once everything appended before it has completed
  //   wait_event everything appended after it waits until `e` is signalled
  //   timestamp  the device's global timestamp, written to `dst` when the list reaches it
  void copy(void* dst, const void* src, size_t bytes);
  // a 2D copy (zeCommandListAppendMemoryCopyRegion, depth 0) - `rows` rows of `width` bytes from
  // `src` at `src_pitch` to `dst` at `dst_pitch`: a drafter's taps, the chunk's residual rows into the
  // [row][tap][hidden] staging. Same rules as copy().
  void copy_2d(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows);
  // `bytes` (whole words) of zeros at `dst` (zeCommandListAppendMemoryFill). Same rules as copy().
  void zero(void* dst, size_t bytes);
  void signal(ze_event_handle_t e);
  void wait_event(ze_event_handle_t e);
  void wait_arrival(const l0::SyncEventPool& pool, uint32_t card, uint32_t i);   // SyncEventPool::await on this list
  void timestamp(uint64_t* dst);
  // wait() with a bound: true once everything appended has completed, false when
  // `timeout_ns` passed first (the list keeps running).
  bool wait_for(uint64_t timeout_ns);
  // Two of timestamp()'s values as milliseconds (the device's timer frequency and its
  // timestamp width, read once).
  double timestamp_ms(uint64_t begin, uint64_t end) const;

  // Launches appended to the L0 list since construction (or the last
  // reset_launches()). The prefill step's anatomy report is launch arithmetic,
  // and `gdn_chunk`'s ten-launches-per-GDN-layer contract is asserted through
  // this counter rather than restated in prose.
  size_t launches() const;
  void reset_launches();

  // Diagnostic only: timestamp L0 launches and measure host launch submission.
  // GPU execution and host submission overlap; these times are not additive.
  // Enabled by B70_PREFILL_PROFILE=1 (=2 also names every launch), or explicitly by tests. Changing mode
  // drains the list. take_launch_metrics() drains timestamp results and clears
  // the counters after the caller has waited; it does not synchronize itself.
  void set_profiling(bool enabled);
  LaunchMetrics take_launch_metrics();
  // profile_wait's phase waits on this list (on by default). A list that waits on another card's events (a tp
  // wavefront) turns them off: a host wait there would wait for launches the host has not appended yet. Its
  // launches are still timed; the caller reads them with take_launch_metrics().
  void set_phase_waits(bool on);
  bool phase_waits() const;

 private:
  void launch_impl(ze_kernel_handle_t k, uint32_t gx, uint32_t gy, uint32_t gz,
                   std::span<const KernelArg> args, l0::Event* signal, l0::Kernel* owner);
  void group_begin(std::span<const void* const> shared);
  void group_end();
  struct Impl;
  Impl* p_ = nullptr;
};

}  // namespace runtime::prefill
