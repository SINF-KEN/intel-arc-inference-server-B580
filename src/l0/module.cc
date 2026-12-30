#include "l0/module.h"
#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <vector>
#include "l0/error.h"
#include "l0/gpu_info.h"
#include "l0/kernel.h"

namespace l0 {
namespace {
// The ocloc device the kernels in bin_path's directory were built for.
std::string build_target(const std::string& bin_path) {
  std::ifstream stamp(std::filesystem::path(bin_path).parent_path() / ".ocloc-toolchain");
  constexpr std::string_view key = "B70_OCLOC_DEVICE=";
  std::string target = "unknown";
  for (std::string line; std::getline(stamp, line);)
    if (line.starts_with(key)) target = line.substr(key.size());
  return target;
}
std::string wrong_build(const Context& ctx, const std::string& target) {
  const uint32_t ip = ctx.ip_version();
  const uint32_t id = ctx.props().deviceId;
  const std::string fix =
      id == 0xE20B ? "an Arc B580 runs the bmg-g21 build: rebuild with -DB70_OCLOC_DEVICE=bmg-g21"
      : id == 0xE211 ? "an Arc Pro B60 runs the bmg-g21 build: the -bmg-g21 image or tarball, or rebuild with "
                       "-DB70_OCLOC_DEVICE=bmg-g21"
      : id == 0xE223 || id == 0xE222
          ? "an Arc Pro B70 or B65 runs the default build (bmg-g31): the image or tarball without -bmg-g21, or "
            "rebuild with -DB70_OCLOC_DEVICE=bmg-g31"
      : is_d270(id) ? "an Intel D270 runs the cri build: the -cri image or tarball, or rebuild with "
                      "-DB70_OCLOC_DEVICE=cri"
                    : "rebuild with -DB70_OCLOC_DEVICE=<ocloc device of this card>";
  return std::format("{} (device ID 0x{:04X}, IP version {}), kernel build target {}: the kernels are built for another "
                     "GPU die; {}", ctx.name(), id, ip ? std::format("0x{:08X}", ip) : "unavailable", target, fix);
}
}  // namespace
Module::Module(Context& ctx, const std::string& bin_path) {
  ctx.reserve_scratch(std::filesystem::path(bin_path).parent_path().string());
  load(ctx, bin_path);
}
void Module::load(Context& ctx, const std::string& bin_path) {
  name_ = std::filesystem::path(bin_path).stem().string();
  // A D270 runs its own build only.
  if (is_d270(ctx.props().deviceId))
    if (const std::string target = build_target(bin_path); !runs_build(ctx.props().deviceId, target))
      throw std::runtime_error(wrong_build(ctx, target));
  std::ifstream f(bin_path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open kernel binary: " + bin_path);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

  ze_module_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  d.format = ZE_MODULE_FORMAT_NATIVE;
  d.inputSize = bytes.size();
  d.pInputModule = bytes.data();
  ze_module_build_log_handle_t log = nullptr;
  ze_result_t r = zeModuleCreate(ctx.handle(), ctx.device(), &d, &m_, &log);
  if (r != ZE_RESULT_SUCCESS) {
    std::string text;
    if (log) {
      size_t n = 0;
      zeModuleBuildLogGetString(log, &n, nullptr);
      text.resize(n);
      zeModuleBuildLogGetString(log, &n, text.data());
      zeModuleBuildLogDestroy(log);
    }
    if (r == ZE_RESULT_ERROR_INVALID_NATIVE_BINARY) {
      throw std::runtime_error(std::format("zeModuleCreate({}) -> {}: {}\n{}", bin_path, result_name(r),
                                           wrong_build(ctx, build_target(bin_path)), text));
    }
    throw std::runtime_error("zeModuleCreate(" + bin_path + ") -> " + result_name(r) + "\n" + text);
  }
  if (log) zeModuleBuildLogDestroy(log);
}
Module::~Module() {
  if (m_) zeModuleDestroy(m_);
}
Kernel Module::kernel(const char* name) { return Kernel(*this, name); }
bool Module::has(const char* name) const {
  uint32_t n = 0;
  ZE_CHECK(zeModuleGetKernelNames(m_, &n, nullptr));
  std::vector<const char*> names(n);
  ZE_CHECK(zeModuleGetKernelNames(m_, &n, names.data()));
  return std::ranges::contains(names, std::string_view(name), [](const char* s) { return std::string_view(s); });
}
}  // namespace l0
