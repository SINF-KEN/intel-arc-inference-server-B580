#pragma once
#include <map>
#include <memory>
#include <string>

#include <cstdint>

#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"

namespace runtime::prefill {

class Context;

// The prefill path's module/kernel cache - `kernel(variant,
// entry)`, living **beside** `Context` rather than on it.
//
// **Why it is not a member of `Context`.** `l0::Module` and `l0::Kernel` are `b70_l0` symbols
// with out-of-line constructors, and this class hands `Context` a
// `ze_kernel_handle_t` through `l0::Kernel::handle()`, which is inline.
//
// Semantics are `runtime::Capture::kernel()`'s (`capture.cc:246-267`): one
// `l0::Module` per variant and one `l0::Kernel` per (variant, entry), both
// cached for the cache's lifetime, so a chunk that launches the same ten
// kernels for 48 GDN layers loads ten binaries once.
//
// **No work-group size argument.** `Context::launch` reads the kernel's own
// `reqd_work_group_size` (every prefill `.cl` declares one, as every decode one
// does) and rejects a kernel without it by name. Passing the width again here
// would be a second home for a number the binary already bakes - exactly the
// failure mode `DecodeScratch::kAttnBlock`'s comment describes.
class KernelCache {
 public:
  explicit KernelCache(l0::Context& ctx) : ctx_(ctx) {}

  // `variant` is the ocloc target name (`kernels::pf_gdn_conv_variant()`),
  // `entry` the `__kernel` symbol inside it. Throws, naming both, if the
  // binary or the entry point is absent.
  l0::Kernel& get(const std::string& variant, const char* entry);
  l0::Kernel& operator()(const std::string& variant, const char* entry) {
    return get(variant, entry);
  }

  // The use whose second binaries (kernels::variant_for) `get` hands out from here on; "": every variant's own.
  void use(const std::string& name) { use_ = name; }

  // The SiLU epilogues' table (SILU_SIG: pf_gemm.cl's pf_silu_table), bf16 [65536], entry h the epilogue's own
  // rne(silu(bf16 h)): written on this cache's device by the first call, on `cx`'s list ahead of the launch that
  // reads it (an in-order list), and kept for the cache's lifetime. 128 KiB.
  const uint16_t* silu_table(Context& cx);

  size_t modules() const { return modules_.size(); }
  size_t kernels() const { return kernels_.size(); }
  l0::Context& l0() const { return ctx_; }

 private:
  l0::Kernel& load(const std::string& variant, const char* entry);
  l0::Context& ctx_;
  std::string use_;
  std::map<std::string, std::string> second_;   // "<use>/<variant>" -> kernels::variant_for
  std::map<std::string, std::shared_ptr<l0::Module>> modules_;
  std::map<std::string, std::unique_ptr<l0::Kernel>> kernels_;
  std::unique_ptr<l0::Mem> silu_;
};

}  // namespace runtime::prefill
