#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

#include "kernels/kernels.h"

namespace kernels {

std::string resolve_kernel_dir(const std::string& compiled, const std::string& exe_path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (fs::is_directory(compiled, ec)) return compiled;
  std::string beside;
  if (!exe_path.empty()) {
    const fs::path rel = fs::path(exe_path).parent_path() / ".." / "kernels";
    beside = rel.lexically_normal().string();
    const fs::path abs = fs::weakly_canonical(rel, ec);
    if (!ec && fs::is_directory(abs, ec)) return abs.string();
  }
  throw std::runtime_error("no compiled kernel directory found: looked at '" + compiled + "' and '" +
                           (beside.empty() ? std::string("<the executable's directory>/../kernels") : beside) + "'");
}

const std::string& kernel_dir() {
  static const std::string dir = [] {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    return resolve_kernel_dir(compiled_kernel_dir(), ec ? std::string() : exe.string());
  }();
  return dir;
}

namespace {
bool own_binaries_only() {   // B70_EXTRA_KERNELS=0: the variant's own binary even where an extra form is built
  const char* use_extra = std::getenv("B70_EXTRA_KERNELS");
  return use_extra && std::string(use_extra) == "0";
}
}  // namespace

std::string variant_path(const std::string& dir, const std::string& variant) {
  std::error_code ec;
  const std::string extra = dir + "/extra_" + variant + ".bin";
  if (!own_binaries_only() && std::filesystem::exists(extra, ec)) return extra;
  return dir + "/" + variant + ".bin";
}

std::string path(const std::string& variant) { return variant_path(kernel_dir(), variant); }

std::string variant_for(const std::string& dir, const std::string& use, const std::string& variant) {
  std::error_code ec;
  const std::string second = use + "_" + variant;
  return !own_binaries_only() && std::filesystem::exists(dir + "/" + second + ".bin", ec) ? second : variant;
}

std::string variant_for(const std::string& use, const std::string& variant) {
  return own_binaries_only() ? variant : variant_for(kernel_dir(), use, variant);
}

}  // namespace kernels
