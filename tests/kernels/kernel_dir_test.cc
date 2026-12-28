// The kernel directory lookup (src/kernels/kernel_dir.cc): the compiled-in path wins when it exists; an
// extracted release tarball's <executable's directory>/../kernels is the fallback; with neither, one plain
// sentence names both places; a variant's extra form (extra_<variant>.bin) stands in for it where built. Host only - it drives the pure resolve_kernel_dir with its own directories.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "check.h"
#include "kernels/kernels.h"

namespace {
namespace fs = std::filesystem;

void check_lookup() {
  const fs::path root = fs::temp_directory_path() / "b70_kernel_dir_test";
  fs::remove_all(root);
  fs::create_directories(root / "bin");
  fs::create_directories(root / "kernels");
  fs::create_directories(root / "build" / "kernels");
  fs::create_directories(root / "empty" / "bin");
  const std::string exe = (root / "bin" / "b70-serve").string();
  const std::string compiled = (root / "build" / "kernels").string();
  const std::string missing = (root / "elsewhere" / "kernels").string();
  // The compiled-in directory exists: it wins, even beside an executable with its own kernels/.
  CHECK_EQ(kernels::resolve_kernel_dir(compiled, exe), compiled);
  // The compiled-in directory is missing: the executable's ../kernels.
  CHECK_EQ(kernels::resolve_kernel_dir(missing, exe), fs::weakly_canonical(root / "kernels").string());
  // Neither: one sentence naming both places.
  const std::string lonely = (root / "empty" / "bin" / "b70-decode").string();
  bool threw = false;
  try {
    (void)kernels::resolve_kernel_dir(missing, lonely);
  } catch (const std::runtime_error& e) {
    threw = true;
    const std::string msg = e.what();
    CHECK(msg.find(missing) != std::string::npos);
    CHECK(msg.find((root / "empty" / "kernels").string()) != std::string::npos);
  }
  CHECK(threw);
  // A variant's extra form stands in for it where it is built, the variant itself everywhere else.
  const std::string kd = (root / "kernels").string();
  { std::FILE* f = std::fopen((root / "kernels" / "extra_a.bin").string().c_str(), "w"); CHECK(f); std::fclose(f); }
  CHECK_EQ(kernels::variant_path(kd, "a"), kd + "/extra_a.bin");
  CHECK_EQ(kernels::variant_path(kd, "b"), kd + "/b.bin");
  // A second binary for a use: named where it is built, the variant itself (and so its own path) everywhere else.
  { std::FILE* f = std::fopen((root / "kernels" / "short_a.bin").string().c_str(), "w"); CHECK(f); std::fclose(f); }
  CHECK_EQ(kernels::variant_for(kd, "short", "a"), std::string("short_a"));
  CHECK_EQ(kernels::variant_path(kd, kernels::variant_for(kd, "short", "a")), kd + "/short_a.bin");
  CHECK_EQ(kernels::variant_for(kd, "short", "b"), std::string("b"));
  CHECK_EQ(kernels::variant_for(kd, "wave", "a"), std::string("a"));
  setenv("B70_EXTRA_KERNELS", "0", 1);   // the variant's own binary, as a test of it runs
  CHECK_EQ(kernels::variant_path(kd, "a"), kd + "/a.bin");
  CHECK_EQ(kernels::variant_for(kd, "short", "a"), std::string("a"));
  unsetenv("B70_EXTRA_KERNELS");
  fs::remove_all(root);
  std::printf("kernel_dir: the compiled-in path wins, <executable>/../kernels falls back, neither names both; an extra form stands in for its variant and a second binary is named for its use, unless B70_EXTRA_KERNELS=0\n");
}
}  // namespace

int main() {
  check_lookup();
  return 0;
}
