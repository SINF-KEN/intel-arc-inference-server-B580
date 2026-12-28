#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "l0/memory.h"
#include "runtime/prefill/context.h"
#include "runtime/qwen4exp/qwen4exp_cpu_experts.h"

namespace runtime::qwen4exp {

// One card, Qwen4-35B-A3B, l0-int8. Route after the GPU sort so the two sides
// use identical token indices, quantized activations and output row numbers.
class HostPrefill {
 public:
  static constexpr uint32_t kLimit = 256;
  static bool enabled(const model::Qwen4ExpDesc& d, CpuExperts* cpu, size_t tokens);
  HostPrefill(l0::Context& ctx, CpuExperts& cpu, uint64_t timeout_ns);
  void split(prefill::Context& cx, const loader::Q4Layer& layer, const uint16_t* sig,
             uint32_t tokens, uint32_t rows, uint32_t nitems, const void* x, const void* scales,
             const void* row_tok, void* items);
  void finish(prefill::Context& cx, uint16_t* out);

 private:
  struct Data;
  struct Job {
    const uint32_t* gu;
    const uint32_t* dn;
    uint32_t row, offset, count;
  };
  CpuExperts& cpu_;
  uint64_t timeout_ns_;
  bool check_, have_sig_ = false;
  l0::Mem staging_;
  std::unique_ptr<l0::Mem> ref_;
  std::vector<Job> jobs_;
  std::atomic<unsigned> next_{0};
  static void work(void*, unsigned, unsigned);
};

}  // namespace runtime::qwen4exp
