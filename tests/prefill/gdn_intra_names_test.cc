// Which binary the GDN's intra-chunk launch takes (runtime::prefill::gdn_intra_variant), for every model with that launch,
// one card and a tensor-parallel card, the bf16 and the int8 prompt pass, in a kernel folder with and without the int8
// pass's own binaries:
//   Qwen3.8-27B, Qwen4-35B-A3B      the int8 pass its own where it is built, else the plain one
//   Qwen3.8-Flash-Next, Qwen4-27B   always the plain one, though a Flash-Next tp card has a Qwen3.8 tp card's heads
//   every bf16 pass                 always the plain one
// and the names' lists hold the plain one everywhere. Host only (names, no device).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "model/model_desc.h"
#include "model/qwen4exp.h"
#include "runtime/prefill/gdn.h"
#include "runtime/tp_names.h"

namespace {
namespace fs = std::filesystem;
namespace kq = kernels::qwen4exp;
using runtime::prefill::gdn_intra_variant;

constexpr char kQ4dConfig[] = {
#embed "../../tools/testdata/q4d.config.json" suffix(, 0)
};
constexpr char kQ4mConfig[] = {
#embed "../../tools/testdata/q4m.config.json" suffix(, 0)
};

struct Dirs {
  std::string without, with, extra;   // no _I8 binary; each head set's as <variant>_I8.bin; as extra_<variant>_I8.bin
};

template <class Desc>
void check(const char* what, const Desc& card, bool own, const Dirs& dirs) {
  const std::string plain = kernels::pf_gdn_intra_variant(card.gdn_k_heads, card.gdn_v_heads);
  for (const std::string& dir : {dirs.without, dirs.with, dirs.extra}) CHECK_EQ(gdn_intra_variant(card, false, dir), plain);
  CHECK_EQ(gdn_intra_variant(card, true, dirs.without), plain);
  for (const std::string& dir : {dirs.with, dirs.extra})
    CHECK_EQ(gdn_intra_variant(card, true, dir), own ? plain + "_I8" : plain);
  setenv("B70_EXTRA_KERNELS", "0", 1);
  CHECK_EQ(gdn_intra_variant(card, true, dirs.extra), plain);
  unsetenv("B70_EXTRA_KERNELS");
  std::printf("%-24s bf16 pass %-22s int8 pass %s\n", what, plain.c_str(), gdn_intra_variant(card, true, dirs.with).c_str());
}

void check_q4(const std::string& name, const model::Qwen4ExpDesc& d, bool own, const Dirs& dirs) {
  const auto holds = [](const std::vector<std::string>& v, const model::Qwen4ExpDesc& card) {
    return std::ranges::find(v, kernels::pf_gdn_intra_variant(card.gdn_k_heads, card.gdn_v_heads)) != v.end();
  };
  check((name + ", one card").c_str(), d, own, dirs);
  CHECK(holds(kq::prefill_variants(d), d));
  for (uint32_t rank : {0u, 1u}) {
    const model::Qwen4ExpDesc card = model::q4_tp_card(d, rank);
    check((name + ", tp").c_str(), card, own, dirs);
    CHECK(holds(kq::tp_prefill_variants(d), card));
  }
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / "b70_gdn_intra_names_test";
  fs::remove_all(root);
  const Dirs dirs{(root / "without").string(), (root / "with").string(), (root / "extra").string()};
  for (const std::string& d : {dirs.without, dirs.with, dirs.extra}) fs::create_directories(d);
  for (const auto& [k, v] : {std::pair{16u, 48u}, {8u, 24u}, {16u, 32u}, {8u, 16u}})
    for (const std::string& f : {dirs.with + "/", dirs.extra + "/extra_"}) {
      std::FILE* out = std::fopen((f + kernels::pf_gdn_intra_variant(k, v) + "_I8.bin").c_str(), "w");
      CHECK(out);
      std::fclose(out);
    }

  check("Qwen3.8-27B, one card", model::qwen38(), true, dirs);
  for (const model::TpCrossing c : {model::TpCrossing::Folded, model::TpCrossing::Slices})
    check("Qwen3.8-27B, tp", model::tp_card_desc(model::qwen38(), c), true, dirs);
  CHECK(runtime::tp_prefill_names(false).contains("pf_gdn_intra_GK8V24"));

  check_q4("Qwen4-35B-A3B", model::qwen4exp_desc(common::json::parse(kQ4mConfig), {}), true, dirs);
  check_q4("Flash-Next", model::qwen4exp(), false, dirs);
  check_q4("Qwen4-27B", model::qwen4exp_desc(common::json::parse(kQ4dConfig), {}), false, dirs);
  fs::remove_all(root);
  std::puts("gdn_intra_names_test OK");
  return 0;
}
