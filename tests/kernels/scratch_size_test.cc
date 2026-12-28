// No kernel the engine can launch needs more scratch a thread than l0::Context::reserve_scratch sets aside at load
// (l0::Context::kScratchReserve): one that did would make the driver replace the scratch buffer in the middle of a
// session, under lists that still use it (tests/l0/scratch_reserve_test.cc). Read from the built binaries' zeinfo (each
// entry's `type: scratch`), so no card is needed; an extra_<name>.bin beside a binary is read too.
//
// usage: scratch_size_test <file of names, one a line> [<kernel dir>]     default: this build's kernel directory
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "check.h"
#include "kernels/kernels.h"
#include "l0/context.h"

namespace {
// The largest scratch entry of a binary's kernels, 0 without one. zeinfo is YAML text inside the ELF file:
// "- type: scratch", "usage: ...", "size: N", in that order.
uint32_t scratch_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  const std::string b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  uint32_t most = 0;
  for (size_t at = b.find("type:"); at != std::string::npos; at = b.find("type:", at + 1)) {
    const size_t v = b.find_first_not_of(' ', at + 5);
    if (v == std::string::npos || b.compare(v, 8, "scratch\n") != 0) continue;
    const size_t size = b.find("size:", v);
    CHECK(size != std::string::npos);
    most = std::max(most, uint32_t(std::strtoul(b.c_str() + size + 5, nullptr, 10)));
  }
  return most;
}
}  // namespace

int main(int argc, char** argv) {
  CHECK(argc >= 2);
  const std::string dir = argc > 2 ? argv[2] : kernels::kernel_dir();
  CHECK_EQ(scratch_bytes(dir + "/scratch_reserve.bin"), l0::Context::kScratchReserve);
  std::ifstream names(argv[1]);
  size_t read = 0, with = 0, bad = 0;
  uint32_t most = 0;
  std::string most_name;
  for (std::string name; std::getline(names, name);)
    for (const std::string& v : {name, "extra_" + name}) {
      const std::string path = dir + "/" + v + ".bin";
      if (name.empty() || name == "scratch_reserve" || !std::filesystem::exists(path)) continue;
      const uint32_t s = scratch_bytes(path);
      ++read;
      with += s != 0;
      if (s > most) most = s, most_name = v;
      if (s <= l0::Context::kScratchReserve) continue;
      ++bad;
      std::printf("FAIL %s: %u B of scratch a thread, more than the %u B reserved at load\n", v.c_str(), s,
                  l0::Context::kScratchReserve);
    }
  std::printf("%zu binaries, %zu with scratch, the largest %u B (%s)\n", read, with, most, most_name.c_str());
  CHECK(read > 0);
  return bad ? 1 : 0;
}
