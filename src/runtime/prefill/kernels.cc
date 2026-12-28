#include "runtime/prefill/kernels.h"

#include <stdexcept>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "runtime/prefill/context.h"

namespace runtime::prefill {

l0::Kernel& KernelCache::get(const std::string& variant, const char* entry) {
  if (use_.empty()) return load(variant, entry);
  const auto [at, first] = second_.try_emplace(use_ + "/" + variant);
  if (first) at->second = kernels::variant_for(use_, variant);
  return load(at->second, entry);
}

l0::Kernel& KernelCache::load(const std::string& variant, const char* entry) {
  auto m = modules_.find(variant);
  if (m == modules_.end()) {
    try {
      m = modules_.emplace(variant, ctx_.module(kernels::path(variant)))
              .first;
    } catch (const std::exception& e) {
      // The variant name IS the file name (`kernels::path`), so a missing
      // binary is a build-graph bug - an `add_ocloc_kernel` row that does not
      // exist, or a test target missing its `add_dependencies`. Say which.
      throw std::runtime_error("prefill::KernelCache: cannot load variant '" + variant +
                               "' (" + kernels::path(variant) + "): " + e.what());
    }
  }
  const std::string key = variant + "/" + entry;
  auto k = kernels_.find(key);
  if (k == kernels_.end()) {
    try {
      k = kernels_.emplace(key, std::make_unique<l0::Kernel>(*m->second, entry)).first;
    } catch (const std::exception& e) {
      throw std::runtime_error("prefill::KernelCache: variant '" + variant +
                               "' has no entry point '" + std::string(entry) + "': " + e.what());
    }
  }
  return *k->second;
}

const uint16_t* KernelCache::silu_table(Context& cx) {
  if (!silu_) {
    silu_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, size_t(65536) * sizeof(uint16_t));
    cx.launch(get(kernels::pf_gemm_silu_variant(), "pf_silu_table"), 65536 / 256, 1, 1, {PtrArg(silu_->ptr())});
  }
  return silu_->as<uint16_t>();
}

}  // namespace runtime::prefill
