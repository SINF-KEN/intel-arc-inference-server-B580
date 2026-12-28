// A context's first launch brings the driver's scratch buffer to its final size (l0::Context::reserve_scratch), so no
// later launch replaces it. All lists and queues of a card share that one buffer, and compute-runtime before 26.48
// rewrites the address a list's submitted kernels read it through when it grows (page faults or wrong results).
// Checked: an immediate list has 400 launches in flight that spill 896 B a thread (df_candidate_stage1), a second one
// runs a kernel that spills 5,504 (pf_gemm_i8 at 256 rows a group), the first list launches again. The buffer must not
// have grown - the process's device memory, which grows by 32 MiB without the reserve - and every launch's output must
// be the first one's.
//
// usage: scratch_reserve_test [--no-reserve]     --no-reserve: fails on the growth
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/error.h"
#include "l0/memory.h"

namespace {
// A kernel loaded past l0::Module, whose constructor launches the reserve.
struct Raw {
  Raw(l0::Context& ctx, const std::string& variant, const char* name) {
    std::ifstream f(kernels::path(variant), std::ios::binary);
    CHECK(f.good());
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    ze_module_desc_t md{};
    md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    md.format = ZE_MODULE_FORMAT_NATIVE;
    md.inputSize = bytes.size();
    md.pInputModule = bytes.data();
    ZE_CHECK(zeModuleCreate(ctx.handle(), ctx.device(), &md, &m, nullptr));
    ze_kernel_desc_t kd{};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = name;
    ZE_CHECK(zeKernelCreate(m, &kd, &k));
    p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ZE_CHECK(zeKernelGetProperties(k, &p));
    ZE_CHECK(zeKernelSetGroupSize(k, p.requiredGroupSizeX, p.requiredGroupSizeY, p.requiredGroupSizeZ));
  }
  template <class T>
  void arg(uint32_t i, const T& v) {
    ZE_CHECK(zeKernelSetArgumentValue(k, i, sizeof(T), &v));
  }
  void launch(l0::CmdList& l, uint32_t gx, uint32_t gy) {
    const ze_group_count_t g{gx, gy, 1};
    ZE_CHECK(zeCommandListAppendLaunchKernel(l.handle(), k, &g, nullptr, 0, nullptr));
  }
  ze_module_handle_t m = nullptr;
  ze_kernel_handle_t k = nullptr;
  ze_kernel_properties_t p{};
};

// This process's device memory in KiB (the DRM files' fdinfo).
long device_memory() {
  long most = 0;
  for (const auto& e : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
    std::ifstream f(e.path());
    for (std::string l; std::getline(f, l);)
      if (l.starts_with("drm-total-vram"))
        most = std::max(most, std::atol(l.c_str() + l.find(':') + 1) * (l.find("MiB") != std::string::npos ? 1024 : 1));
  }
  return most;
}
}  // namespace

int main(int argc, char** argv) {
  const bool reserve = !(argc > 1 && std::strcmp(argv[1], "--no-reserve") == 0);
  l0::Context ctx(0);
  if (reserve) ctx.reserve_scratch(kernels::kernel_dir());

  constexpr uint32_t kN = 100032, kChunks = (kN + 4095) / 4096, kC = 64;
  Raw small(ctx, "df_candidate_R7_N100032_U100032_K64", "df_candidate_stage1");
  Raw large(ctx, "pf_gemm_i8_G", "pf_gemm_i8");
  std::printf("spill a thread: %u B, then %u B%s\n", small.p.spillMemSize, large.p.spillMemSize,
              reserve ? "" : " (no reserve)");
  CHECK(small.p.spillMemSize > 0);
  CHECK(small.p.spillMemSize <= 4096 && large.p.spillMemSize > 4096);

  constexpr uint32_t kD = 1024, kRuns = 400;   // pf_gemm_i8 on [1024][1024] zeros, more than its one group touches
  constexpr size_t kPart = size_t(kChunks) * kC * 2;   // stage 1's words a run
  l0::Mem logits(ctx, l0::MemKind::Shared, size_t(kN) * 4), part(ctx, l0::MemKind::Shared, (kRuns + 1) * kPart * 4);
  l0::Mem in(ctx, l0::MemKind::Device, size_t(kD) * kD * 4), out(ctx, l0::MemKind::Device, size_t(kD) * kD * 4);
  for (uint32_t i = 0; i < kN; ++i) logits.as<float>()[i] = float((i * 7919u) % kN);
  std::memset(part.ptr(), 0, part.size());
  for (uint32_t i = 0; i < 4; ++i) large.arg<const void*>(i, in.ptr());
  large.arg<const void*>(4, out.ptr());
  for (uint32_t i = 5; i < 11; ++i) large.arg<uint32_t>(i, kD);

  l0::CmdList a = l0::CmdList::immediate_async(ctx), b = l0::CmdList::immediate_async(ctx);
  const auto run_small = [&](uint32_t run) {
    small.arg<const void*>(0, logits.ptr());
    small.arg<const void*>(1, part.as<uint32_t>() + run * kPart);
    small.launch(a, kChunks, 1);
  };
  b.fill(in.ptr(), 0, in.size());
  b.host_synchronize();
  run_small(0);
  a.host_synchronize();
  const long before = device_memory();
  CHECK(before > 0);
  for (uint32_t i = 1; i < kRuns; ++i) run_small(i);
  large.launch(b, 1, 1);
  run_small(kRuns);
  const long grown = device_memory() - before;
  a.host_synchronize();
  b.host_synchronize();

  uint32_t wrong = 0;
  for (uint32_t i = 1; i <= kRuns; ++i)
    wrong += std::memcmp(part.as<uint32_t>(), part.as<uint32_t>() + i * kPart, kPart * 4) != 0;
  std::printf("device memory grew by %ld KiB, %u of %u outputs differ\n", grown, wrong, kRuns);
  CHECK(std::vector<uint32_t>(part.as<uint32_t>(), part.as<uint32_t>() + kPart) != std::vector<uint32_t>(kPart, 0));
  CHECK_EQ(wrong, 0u);
  CHECK(grown < 8 * 1024);
  std::printf("scratch_reserve_test: ok\n");
}
