// How long a kernel waits for the other card's part that never comes: every built kernel that waits, launched alone on one
// card over zeroed buffers, at every row count built. The kernels are read from the kernel directory, so a new one is
// measured, or named as not understood, without a line here. For each:
//   - it takes the arguments this test knows, and the launch records the timeout;
//   - at the rounds the engines give it (runtime::tp::spin_rounds of its kind) it lasts at most 3 s (kWaitMostUs), and the
//     three counts of a flag's wait together less than the 5 s after which a driver resets a card (kDriverUs). And at
//     least 0.9 s: a kernel in a slower one's kind would give up on a card that is only late.
// A kernel that fails is a line with its name, and the others still run. Prints the measured microseconds a round, each
// kernel's and each kind's, which runtime::tp::round_us holds.
//   wait_rounds_test --names   reads the directory only, no card: every kernel that crosses between two cards is understood
// Exits 77 (SKIP) without a card or without any of the kernels.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/tp_protocol.h"

namespace {
namespace tp = runtime::tp;
using tp::Wait;
constexpr uint32_t kRounds = 1u << 18;   // 0.03 to 0.33 s
constexpr uint32_t kMuseHidden = 6656;

struct Case {
  Wait kind;
  std::string variant;
  const char* kernel;
  uint32_t gx, gy, gz;   // work-groups, of the size the binary requires
  // the arguments: p a zeroed buffer of its own, s the state words, L the rounds, 0 / 1 that number, m a Control with
  // `rows` active, h the header of a prompt chunk with `rows` routed rows
  std::string args;
  uint32_t rows;
  bool sure = true;   // false: a binary of this name may hold no kernel that waits
};

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// The number behind `key` in a variant's name ("_K5120": 5120), 0 without one.
uint32_t number(const std::string& v, const std::string& key) {
  const size_t at = v.find(key);
  return at == std::string::npos ? 0 : uint32_t(std::strtoul(v.c_str() + at + key.size(), nullptr, 10));
}

// The waiting kernels of a binary by its name; nullopt: it crosses between two cards and is not understood.
std::optional<std::vector<Case>> waits_of(const std::string& v) {
  const uint32_t M = number(v, "_M");
  if (v.starts_with("tp_cross_")) {
    const uint32_t K = number(v, "_K"), G = number(v, "_G");
    if (!has(v, "_R0")) return std::vector<Case>{};   // card 1's: the same waits
    if (M == 0 || K == 0 || G == 0) return std::nullopt;
    if (K / G == 256 && K == 2304) {   // Inkling's mailbox; tp_mail_conv: a work-group takes a strip of all rows
      const bool rows = has(v, "_CONV_ROWS"), conv = has(v, "_CONV");
      const std::string args = std::string("pppp" "sL" "p") + (conv ? "ppppp" : "") + (rows ? "p1" : "");
      return std::vector{Case{Wait::Word, v, conv ? "tp_mail_conv" : "tp_mail", G, conv ? 1 : M, 1, args, M}};
    }
    if (has(v, "_HCT")) return std::vector{Case{tp::tail_wait(G), v, "tp_sum", 1, M, 1, "ppp" "sL" "mpppp", M}};
    if (has(v, "_sum")) return std::vector{Case{tp::flag_wait(M), v, "tp_sum", G, M, 1, "pppp" "sL", M}};
    return std::vector{Case{tp::flag_wait(M), v, "tp_res_fold", G, M, 1, "ppppp" "sL", M}};
  }
  if (v.starts_with("q4_moe_M") && number(v, "_D") == 8 * number(v, "_I")) {   // a card's half of the experts' width
    const uint32_t D = number(v, "_D");
    if (has(v, "_HCT"))
      return std::vector{Case{Wait::Pair, v, "q4_moe_finish_mail", 1, M, 1, "pppp" "sL" "0mpppp", M, false}};
    return std::vector{Case{Wait::Pair, v, "q4_moe_finish_mail", D / 256, M, 1, "pppp" "sL" "0p", M, false}};
  }
  if (v.starts_with("q4_rot_h") && has(v, "_TP")) {
    if (v.starts_with("q4_rot_h_M"))
      return std::vector{Case{Wait::Rotation, v, "q4_rot_h", 3, 10, M, "ppp" "sL" "00", M}};
    std::vector<Case> c;
    for (const uint32_t rows : {64u, 16384u}) {
      if (v.starts_with("q4_rot_h_quant"))
        c.push_back({Wait::Rotation, v, "q4_rot_h_quant", 3, rows, 1, "phpppp" "sL" "00", rows});
      else c.push_back({Wait::Rotation, v, "q4_rot_h", 3, rows, 1, "phpp" "sL" "00", rows});
    }
    return c;
  }
  if (v.starts_with("muse_") && has(v, "_TP")) {
    if (v.starts_with("muse_prep_M") && M <= 16)
      return std::vector{Case{Wait::Word, v, "muse_post_a_tp", kMuseHidden / 256, M, 1, "p1ppp" "sL" "0pp", M, false}};
    if (v.starts_with("muse_post_row_M"))
      return std::vector{Case{Wait::Word, v, "muse_post_row_tp", 1, M, 1, "pppp" "sL" "0pppp", M}};
    if (v == "muse_df_sum_row_TP")
      return std::vector{Case{Wait::Word, v, "muse_df_sum_row", 1, 16, 1, "pppp" "sL" "0", 16}};
    if (v == "muse_df_embed_TP")
      return std::vector{Case{Wait::Word, v, "muse_df_mail_sum", kMuseHidden / 256, 16, 1, "pppp" "sL" "0", 16},
                         Case{Wait::Word, v, "muse_df_topk_merge", 15, 1, 1, "pppp" "sL", 15}};
  }
  return std::vector<Case>{};
}

// The variants of the kernel directory, whichever file kernels::path takes for one.
std::set<std::string> built() {
  std::set<std::string> v;
  std::error_code none;   // a build without kernels has no directory
  for (const auto& f : std::filesystem::directory_iterator(std::filesystem::path(kernels::path("x")).parent_path(), none)) {
    if (f.path().extension() != ".bin") continue;
    std::string name = f.path().stem().string();
    if (name.starts_with("extra_")) name.erase(0, 6);
    v.insert(std::move(name));
  }
  return v;
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);   // the lines before a launch that ends the program
  std::vector<Case> cases;
  bool ok = true;
  for (const std::string& v : built()) {
    const std::optional<std::vector<Case>> c = waits_of(v);
    if (!c) std::printf("%s: a crossing whose wait this test does not know\n", v.c_str());
    else cases.insert(cases.end(), c->begin(), c->end());
    ok = ok && c.has_value();
  }
  if (argc > 1 && std::string(argv[1]) == "--names") {
    std::printf("wait_rounds_test --names: %zu launches: %s\n", cases.size(), ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
  }
  if (cases.empty() || l0::Context::gpu_count() < 1) {
    std::printf("SKIP: no GPU, or none of the kernels is built\n");
    return 77;
  }
  l0::Context ctx(0u);
  l0::Queue queue(ctx);
  l0::Fence fence(queue);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  std::vector<l0::Mem> zeros;   // one an argument, larger than any case's rows
  for (uint32_t i = 0; i < 12; ++i) zeros.emplace_back(ctx, l0::MemKind::Device, size_t(64) << 20, 4096);
  l0::Mem state(ctx, l0::MemKind::Shared, 4096), control(ctx, l0::MemKind::Shared, 4096), header(ctx, l0::MemKind::Shared, 4096);
  std::map<Wait, std::pair<double, double>> seen;   // the least and the most us a round
  for (const Case& c : cases) {
    std::unique_ptr<l0::Module> mod;
    std::unique_ptr<l0::Kernel> k;
    try {
      mod = std::make_unique<l0::Module>(ctx, kernels::path(c.variant));
      k = std::make_unique<l0::Kernel>(*mod, c.kernel);
    } catch (const std::exception& e) {
      if (mod && !c.sure) continue;
      std::printf("%s %s: FAILED, %s\n", c.variant.c_str(), c.kernel, e.what());
      ok = false;
      continue;
    }
    ze_kernel_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    CHECK(zeKernelGetProperties(k->handle(), &p) == ZE_RESULT_SUCCESS);
    if (p.numKernelArgs != c.args.size() || p.requiredGroupSizeX == 0) {   // not launched: an argument would be missing
      std::printf("%s %s: FAILED, %u arguments, %zu known, a required work-group of %u\n", c.variant.c_str(), c.kernel,
                  p.numKernelArgs, c.args.size(), p.requiredGroupSizeX);
      ok = false;
      continue;
    }
    l0::CmdList list = l0::CmdList::regular(ctx);
    try {
      k->group_size(p.requiredGroupSizeX, p.requiredGroupSizeY, p.requiredGroupSizeZ);
      std::memset(state.ptr(), 0, state.size());
      control.as<uint32_t>()[1] = c.rows;
      header.as<uint32_t>()[1] = c.rows;
      uint32_t at = 0, buffer = 0;
      for (const char a : c.args) {
        if (a == 'p') {
          imm.fill(zeros.at(buffer).ptr(), 0u, zeros[buffer].size());
          k->arg_ptr(at++, zeros[buffer++].ptr());
        } else if (a == 's') k->arg_ptr(at++, state.ptr());
        else if (a == 'm') k->arg_ptr(at++, control.ptr());
        else if (a == 'h') k->arg_ptr(at++, header.ptr());
        else k->arg<uint32_t>(at++, a == 'L' ? kRounds : uint32_t(a - '0'));
      }
      list.launch(*k, c.gx, c.gy, c.gz);
      list.close();
    } catch (const std::exception& e) {
      std::printf("%s %s: FAILED, %s\n", c.variant.c_str(), c.kernel, e.what());
      ok = false;
      continue;
    }
    const auto t0 = std::chrono::steady_clock::now();
    queue.execute(list, &fence);
    CHECK(fence.wait_for(uint64_t(20) * 1000000000ull));   // past this the card is lost for the others too
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kRounds;
    const double wait = us * tp::spin_rounds(c.kind);
    const bool timed_out = state.as<uint32_t>()[tp::kStatus] == tp::kTimeout, long_enough = wait >= 9e5;
    const bool short_enough =
        wait <= tp::kWaitMostUs && (!tp::waits_for_flag(c.kind) || tp::kFlagCounts * wait < tp::kDriverUs);
    std::printf("wait kind %u, %-52s %-18s %5u rows: %.3f us a round, %.2f s at the engines' rounds%s%s\n",
                uint32_t(c.kind), c.variant.c_str(), c.kernel, c.rows, us, wait / 1e6,
                timed_out ? "" : " NO TIMEOUT RECORDED", long_enough ? short_enough ? "" : " TOO LONG" : " TOO SHORT");
    ok = ok && timed_out && long_enough && short_enough;
    const auto [it, fresh] = seen.try_emplace(c.kind, us, us);
    if (!fresh) it->second = {std::min(it->second.first, us), std::max(it->second.second, us)};
  }
  for (const auto& [kind, us] : seen)
    std::printf("wait kind %u: %.3f to %.3f us a round, the table says %.3f\n", uint32_t(kind), us.first, us.second,
                tp::round_us(kind));
  std::printf("wait_rounds_test: %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
