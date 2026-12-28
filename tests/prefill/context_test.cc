// The prefill execution context: one ze_context, one immediate list.
// Needs a B70 and the `noop` / `pf_probe_chain` binaries and nothing
// else -- no checkpoint, so no ctest label.
//
// **The 9,000-launch chain is the point of this file.** `gdn_chunk` appends ten
// kernels that feed each other through device buffers with no events between
// them, and `Engine::prefill()` will append thousands. Two properties have to
// hold and neither is provable by reading the driver header:
//
//   (a) arguments are resolved at EACH append, not frozen at the first -- the
//       whole reason this path exists instead of a captured list;
//   (b) appended launches execute IN ORDER with no overlap -- what the
//       Context's in-order list, or its barrier between two launches (Groups::SideBySide),
//       buys and what replaces decode's `M + 3 <= RING` ring-ownership argument.
//
// `pf_chain_step(buf, n, step)` does `buf[i] += step`. Launched 1024 times with
// `step = launch index`, every element must equal sum_{i<1024} i = 523776. A
// frozen argument gives 0; a lost or duplicated increment gives anything else.
//
// What it covers: property (a) - `arg_val(steps[0])` in place of `arg_val(steps[i])` in `chain()` fails the sum - and
// (b) - without the barriers the card may run a launch beside the one before it, and an increment read before the last
// one was written is lost.
//
// Context::group: launches on separate buffers all run, what follows the group sees every one of them, and a group
// whose launches take the same buffer without sharing it is refused.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace {
constexpr uint32_t kN = 4096;        // elements in the chained buffer
// 9,000 is the margin: S3's finished L0 backend will append
// 8,689 launches per chunk between two waits, and this chain has to cover that
// without the pass-2 doubling (2 x kExpected = 80,991,000) overflowing uint32_t.
constexpr uint32_t kLaunches = 9000;
constexpr uint32_t kExpected = kLaunches * (kLaunches - 1) / 2;  // 40495500

// One pass of `kLaunches` appends, each with its own `step` argument. Every
// `step` lives in a vector that outlives the loop: `zeKernelSetArgumentValue`
// copies at append time, so a loop variable would in fact be fine, but the
// vector makes the lifetime rule visible rather than incidental.
void chain(runtime::prefill::Context& cx, l0::Kernel& k, void* buf) {
  using runtime::prefill::arg_val;
  using runtime::prefill::PtrArg;
  std::vector<uint32_t> steps(kLaunches);
  const uint32_t n = kN;
  for (uint32_t i = 0; i < kLaunches; ++i) {
    steps[i] = i;
    cx.launch(k, kN / 256, 1, 1, {PtrArg(buf), arg_val(n), arg_val(steps[i])});
  }
  cx.wait();
}

// every check on one kind of list
void run(l0::Context& ctx, runtime::prefill::Context::Groups groups) {
  runtime::prefill::Context cx(ctx, groups);
  CHECK(cx.ze_context() == ctx.handle());
  CHECK(cx.ze_device() == ctx.device());
  CHECK(cx.l0_list() != nullptr);
  CHECK_EQ(cx.launches(), size_t{0});
  cx.wait();

  l0::Module mod(ctx, kernels::path("noop"));
  l0::Kernel k = mod.kernel("noop");
  CHECK(!k.reqd_group_set());
  l0::Mem out(ctx, l0::MemKind::Shared, 64);
  out.as<uint32_t>()[0] = 0;
  void* out_ptr = out.ptr();
  cx.launch(k, 1, 1, 1, {{&out_ptr, sizeof out_ptr}});
  cx.wait();
  CHECK(k.reqd_group_set());
  CHECK_EQ(out.as<uint32_t>()[0], 42u);
  CHECK_EQ(cx.launches(), size_t{1});

  // Explicit group_size() invalidates the cached reqd_work_group_size flag, and a newly created
  // kernel object starts uncached even if the driver reuses a freed handle address.
  k.group_size(16, 1, 1);
  CHECK(!k.reqd_group_set());
  {
    l0::Kernel k_tmp = mod.kernel("noop");
    CHECK(!k_tmp.reqd_group_set());
    cx.launch(k_tmp, 1, 1, 1, {{&out_ptr, sizeof out_ptr}});
    cx.wait();
    CHECK(k_tmp.reqd_group_set());
  }
  {
    l0::Kernel k_fresh = mod.kernel("noop");
    CHECK(!k_fresh.reqd_group_set());
    out.as<uint32_t>()[0] = 0;
    cx.launch(k_fresh, 1, 1, 1, {{&out_ptr, sizeof out_ptr}});
    cx.wait();
    CHECK(k_fresh.reqd_group_set());
    CHECK_EQ(out.as<uint32_t>()[0], 42u);
  }
  cx.reset_launches();
  cx.launch(k, 1, 1, 1, {{&out_ptr, sizeof out_ptr}});
  cx.wait();
  CHECK(k.reqd_group_set());
  CHECK_EQ(cx.launches(), size_t{1});

  // --- the module/kernel cache ----------------------------------------------
  runtime::prefill::KernelCache kc(ctx);
  l0::Kernel& chain_k = kc.get(kernels::pf_probe_chain_variant(), "pf_chain_step");
  CHECK_EQ(kc.modules(), size_t{1});
  CHECK_EQ(kc.kernels(), size_t{1});
  // Asking again returns THE SAME object: one binary load per variant for a
  // chunk that runs the same ten kernels over 48 layers.
  CHECK(&kc(kernels::pf_probe_chain_variant(), "pf_chain_step") == &chain_k);
  CHECK_EQ(kc.modules(), size_t{1});
  CHECK_EQ(kc.kernels(), size_t{1});

  // --- (a) per-launch arguments and (b) in-order execution ------------------
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  l0::Mem buf(ctx, l0::MemKind::Device, size_t{kN} * sizeof(uint32_t));
  imm.fill(buf.ptr(), 0u, buf.size());
  std::vector<uint32_t> host(kN);

  chain(cx, chain_k, buf.ptr());
  imm.copy(host.data(), buf.ptr(), buf.size());
  for (uint32_t i = 0; i < kN; ++i) CHECK_EQ(host[i], kExpected);
  CHECK_EQ(cx.launches(), size_t{1} + kLaunches);
  std::printf("chain pass 1: every element = %u (= sum_{i<%u} i)\n", kExpected, kLaunches);

  // The same 9,000 launches again on the same Context and the same cached
  // Kernel: the value must DOUBLE, which proves the cache is reusable and that
  // a second pass does not inherit the first pass's frozen arguments.
  chain(cx, chain_k, buf.ptr());
  imm.copy(host.data(), buf.ptr(), buf.size());
  for (uint32_t i = 0; i < kN; ++i) CHECK_EQ(host[i], 2u * kExpected);
  CHECK_EQ(cx.launches(), size_t{1} + 2 * kLaunches);
  std::printf("chain pass 2: every element = %u\n", 2u * kExpected);

  // --- groups ---------------------------------------------------------------
  {
    using runtime::prefill::arg_val;
    using runtime::prefill::PtrArg;
    constexpr uint32_t kParts = 8, kRounds = 200;
    std::vector<l0::Mem> part;
    for (uint32_t i = 0; i < kParts; ++i) {
      part.emplace_back(ctx, l0::MemKind::Device, size_t{kN} * sizeof(uint32_t));
      imm.fill(part.back().ptr(), 0u, part.back().size());
    }
    const uint32_t n = kN;
    for (uint32_t round = 0; round < kRounds; ++round) {   // each group's launches after the group before
      const uint32_t step = round + 1;
      cx.group({}, [&] {
        for (l0::Mem& m : part) cx.launch(chain_k, kN / 256, 1, 1, {PtrArg(m.ptr()), arg_val(n), arg_val(step)});
      });
    }
    std::vector<uint32_t> after(kN);
    cx.copy(after.data(), part.back().ptr(), part.back().size());   // behind the last group
    cx.wait();
    for (uint32_t i = 0; i < kN; ++i) CHECK_EQ(after[i], kRounds * (kRounds + 1) / 2);
    for (l0::Mem& m : part) {
      imm.copy(host.data(), m.ptr(), m.size());
      for (uint32_t i = 0; i < kN; ++i) CHECK_EQ(host[i], kRounds * (kRounds + 1) / 2);
    }
    bool refused = false;
    const uint32_t zero = 0;
    try {
      cx.group({}, [&] {
        for (int i = 0; i < 2; ++i)
          cx.launch(chain_k, kN / 256, 1, 1, {PtrArg(part[0].ptr()), arg_val(n), arg_val(zero)});
      });
    } catch (const std::exception& e) {
      refused = std::string(e.what()).find("pf_chain_step") != std::string::npos;
    }
    CHECK(refused);
    cx.launch(chain_k, kN / 256, 1, 1, {PtrArg(part[0].ptr()), arg_val(n), arg_val(zero)});   // the list goes on
    cx.wait();
  }

  cx.reset_launches();
  CHECK_EQ(cx.launches(), size_t{0});

  // Profiling observes real device work and can reuse its event slots after a
  // drain. It must not alter argument updates or count unprofiled launches.
  cx.set_profiling(true);
  for (uint32_t pass = 0; pass < 2; ++pass) {
    const uint32_t n = kN, increment = pass + 1;
    for (uint32_t launch = 0; launch < 300; ++launch)
      cx.launch(chain_k, kN / 256, 1, 1,
              {runtime::prefill::PtrArg(buf.ptr()), runtime::prefill::arg_val(n),
               runtime::prefill::arg_val(increment)});
    cx.wait();
    const auto metrics = cx.take_launch_metrics();
    CHECK_EQ(metrics.launches, size_t{300});
    CHECK(metrics.gpu_ms > 0.0);
    CHECK(metrics.host_submit_ms > 0.0);
    CHECK_EQ(cx.take_launch_metrics().launches, size_t{0});
  }
  imm.copy(host.data(), buf.ptr(), buf.size());
  for (uint32_t i = 0; i < kN; ++i) CHECK_EQ(host[i], 2u * kExpected + 900u);
  cx.set_profiling(false);
  cx.launch(k, 1, 1, 1, {{&out_ptr, sizeof out_ptr}});
  cx.wait();
  CHECK_EQ(cx.take_launch_metrics().launches, size_t{0});

  // --- misuse is loud -------------------------------------------------------
  // One argument too many: the driver rejects index 3 on a three-argument
  // kernel and the throw names the kernel and the index, not just a hex code.
  {
    bool threw = false;
    const uint32_t n = kN, step = 0, extra = 0;
    try {
      cx.launch(chain_k, kN / 256, 1, 1,
                {runtime::prefill::PtrArg(buf.ptr()), runtime::prefill::arg_val(n),
                 runtime::prefill::arg_val(step), runtime::prefill::arg_val(extra)});
    } catch (const std::exception& e) {
      threw = true;
      const std::string m = e.what();
      std::printf("expected throw: %s\n", m.c_str());
      CHECK(m.find("pf_chain_step") != std::string::npos);
      CHECK(m.find("argument 3") != std::string::npos);
    }
    CHECK(threw);
  }
  // A variant that was never compiled: the message carries the path, because
  // the failure is always a missing add_ocloc_kernel row or a missing
  // add_dependencies, never a run-time condition.
  {
    bool threw = false;
    try {
      kc.get("pf_no_such_variant", "nope");
    } catch (const std::exception& e) {
      threw = true;
      const std::string m = e.what();
      CHECK(m.find("pf_no_such_variant") != std::string::npos);
    }
    CHECK(threw);
  }

}
}  // namespace

int main() {
  l0::Context ctx(0);
  run(ctx, runtime::prefill::Context::Groups::InOrder);
  run(ctx, runtime::prefill::Context::Groups::SideBySide);
  std::printf("context_test OK\n");
  return 0;
}
