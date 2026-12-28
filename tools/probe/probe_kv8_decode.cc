// probe_kv8_decode: plain decode attention at depth, one card, kernels only - the
// production bf16 and int8 v2 pairs beside probe binaries (tools/probe/kv8_decode_ablate.cl,
// or any binary with v2's arguments). One arm is one list of 16 FA layers' launches,
// each layer on its OWN cache (as the engine reads them), over incompressible random data
// (the card compresses constant memory; docs/01-hardware.md). Arms are timed as
// interleaved rounds in rotating order after a warm-up; the medians and the ratios paired
// by round against the first arm are printed.
//
//   probe_kv8_decode <M> <depths,...> <arm> [<arm> ...]
//     arm = <binary>[+<reduce binary>][:x<N>[=<repeat binary>]][@dec|@red]
//                                 int8 when the binary's name holds "KV8" or "kv8", else bf16;
//                                 @dec: the decode launches only, @red: the reduces only;
//                                 `+<v2 binary>` takes the reduce from that binary, and a decode
//                                 binary named *verify_dpas* / *vdpas* binds attn_verify_dpas[_kv8] at its
//                                 own reqd_work_group_size (the verify list's pair)
//                                 `:x<N>` issues the decode launch N times a layer (a 32- / 64-row
//                                 list's chunks of the 16-row line), `=<repeat binary>` takes launches 2..N from
//                                 that binary (a no-loads ablation: what a shared read could save)
// M is 1..8 or 16 (the M of the verify lines). After each depth's rounds every arm with both halves and no
// repeats runs once more on cleared buffers and its partials and outputs are compared word for word with arm 0's
// (the bitwise line: 0 bad words for a probe copy of arm 0's kernel). TFLOP/s counts a DPAS arm's four products
// (q hi / lo against K, P hi / lo against V) over its rows' keys.
//
// Depth is Control::pos (row 0 reads pos + 1 keys).
// Environment, bf16 only:
//   PKD_KV_DUMP=<dir>  every layer's K / V rows (and q, its 8 rows repeated) from probe_decode_attn capture's dump
//                      (kv_k.bin / kv_v.bin, q_<depth>.bin of the first depth) instead of the random fill
//   PKD_ONE_CACHE=1    all 16 layers read layer 0's cache
//   PKD_CAP_PAD=<rows> rows added to every cache's capacity (moves the buffers' relative addresses)
//   PKD_EVENTS=1       every decode launch signals a timestamp event; each arm also prints the median of its decode
//                      kernels' summed durations (`ts dec`)
//   PKD_BLOCKS=<n>     key blocks a row (default 32): the binaries built at TGT n, e.g. the 8-row line's T8 pair
//   (a binary named *ROWS*: the row lists' build, bound with a one-slot row table - row m at depth + m, kv base 0)
//   PKD_TP=1           a tensor-parallel card's heads (12 q / 2 kv): the _Q12KV2 binaries
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/event.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include <level_zero/ze_api.h>
#include "runtime/control.h"

namespace {
using Clock = std::chrono::steady_clock;
constexpr uint32_t kLayers = 16, kRow = 6144;

void fail(const std::string& what) {
  std::fprintf(stderr, "probe_kv8_decode: %s\n", what.c_str());
  std::exit(2);
}

// Incompressible bytes: one xorshift-filled host chunk copied over the buffer at offsets that
// shift by an odd count per copy, so no two cache lines of a layer repeat at the same phase.
void seed(l0::Context& ctx, l0::CmdList& imm, void* dst, size_t bytes, uint32_t salt) {
  const size_t chunk = 32ul << 20;
  std::vector<uint32_t> h(chunk / 4 + 64);
  uint32_t s = 0x9E3779B9u ^ salt;
  for (auto& w : h) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    w = s;
  }
  l0::Mem host(ctx, l0::MemKind::Host, chunk + 256);
  std::memcpy(host.ptr(), h.data(), chunk + 256);
  uint32_t k = 0;
  for (size_t off = 0; off < bytes; off += chunk, ++k)
    imm.copy(static_cast<char*>(dst) + off, static_cast<char*>(host.ptr()) + (k * 68u) % 256u,
             std::min(chunk, bytes - off));
}

struct Arm {
  std::string spec, binary, red_binary, rep_binary;
  bool kv8 = false, dec = true, red = true, dpas = false, rows = false;
  uint32_t reps = 1;
  std::unique_ptr<l0::Module> module, red_module, rep_module;
  std::unique_ptr<l0::CmdList> list;
  std::vector<l0::Kernel> kernels;
  std::vector<l0::Event> ev;
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) fail("usage: probe_kv8_decode <M> <depths,...> <arm> [<arm> ...]");
  const uint32_t M = uint32_t(std::stoul(argv[1]));
  const uint32_t blocks = std::getenv("PKD_BLOCKS") ? uint32_t(std::stoul(std::getenv("PKD_BLOCKS"))) : 32u;
  // a tensor-parallel card's half (12 q / 2 kv, the _Q12KV2 binaries) or the whole model's 24 / 4
  const uint32_t kv_heads = std::getenv("PKD_TP") ? 2u : 4u, q_heads = 6 * kv_heads, kv_row = kv_heads * 256;
  if (!(M >= 1 && M <= 8) && M != 16) fail("M is 1..8 or 16");
  std::vector<uint32_t> depths;
  {
    std::stringstream ss(argv[2]);
    for (std::string t; std::getline(ss, t, ',');) depths.push_back(uint32_t(std::stoul(t)));
  }
  const uint32_t capacity = ((*std::max_element(depths.begin(), depths.end()) + M + 255u) & ~255u) +
                            uint32_t(std::getenv("PKD_CAP_PAD") ? std::stoul(std::getenv("PKD_CAP_PAD")) : 0ul);
  l0::Context ctx(0);
  l0::Queue q(ctx);
  l0::Fence fence(q);
  l0::CmdList imm = l0::CmdList::immediate(ctx);

  std::vector<Arm> arms(argc - 3);
  bool any8 = false, any16 = false;
  for (size_t a = 0; a < arms.size(); ++a) {
    Arm& arm = arms[a];
    arm.spec = argv[3 + a];
    arm.binary = arm.spec.substr(0, arm.spec.find('@'));
    if (arm.binary.find(':') != std::string::npos) {
      std::string r = arm.binary.substr(arm.binary.find(':') + 1);
      arm.binary = arm.binary.substr(0, arm.binary.find(':'));
      if (r.empty() || r[0] != 'x') fail(arm.spec + ": a repeat is :x<N>[=<binary>]");
      if (r.find('=') != std::string::npos) {
        arm.rep_binary = r.substr(r.find('=') + 1);
        r = r.substr(0, r.find('='));
      }
      arm.reps = uint32_t(std::stoul(r.substr(1)));
      if (arm.reps < 1) fail(arm.spec + ": :x<N> needs N >= 1");
    }
    if (arm.binary.find('+') != std::string::npos) {
      arm.red_binary = arm.binary.substr(arm.binary.find('+') + 1);
      arm.binary = arm.binary.substr(0, arm.binary.find('+'));
    }
    arm.dpas = arm.binary.find("verify_dpas") != std::string::npos || arm.binary.find("vdpas") != std::string::npos;
    if (arm.dpas && arm.red_binary.empty()) fail(arm.spec + ": a DPAS arm needs +<v2 binary> for its reduce");
    const std::string part = arm.spec.find('@') == std::string::npos ? "" : arm.spec.substr(arm.spec.find('@') + 1);
    if (part == "dec") arm.red = false;
    else if (part == "red") arm.dec = false;
    else if (!part.empty()) fail("unknown part @" + part);
    arm.kv8 = arm.binary.find("KV8") != std::string::npos || arm.binary.find("kv8") != std::string::npos;
    arm.rows = arm.binary.find("ROWS") != std::string::npos;
    (arm.kv8 ? any8 : any16) = true;
    arm.module = std::make_unique<l0::Module>(ctx, kernels::path(arm.binary));
    if (!arm.red_binary.empty()) arm.red_module = std::make_unique<l0::Module>(ctx, kernels::path(arm.red_binary));
    if (!arm.rep_binary.empty()) arm.rep_module = std::make_unique<l0::Module>(ctx, kernels::path(arm.rep_binary));
  }
  // Per layer: its own K / V (and scales) at `capacity` positions.
  const size_t kv8_bytes = size_t(capacity) * 1024, kv16_bytes = kv8_bytes * 2, sc_bytes = size_t(capacity) * 4 * 2;
  std::vector<std::unique_ptr<l0::Mem>> k8, v8, ks, vs, k16, v16;
  for (uint32_t l = 0; l < kLayers; ++l) {
    if (any8) {
      k8.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, kv8_bytes));
      v8.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, kv8_bytes));
      ks.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sc_bytes));
      vs.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sc_bytes));
      seed(ctx, imm, k8.back()->ptr(), kv8_bytes, 4 * l + 1);
      seed(ctx, imm, v8.back()->ptr(), kv8_bytes, 4 * l + 2);
      // Scales: finite positive fp16 in the writer's range (amax / 127 of rotated rows).
      std::vector<uint16_t> sc(size_t(capacity) * 4);
      std::mt19937 rng(l);
      for (auto& h : sc) h = uint16_t(0x1C00 + rng() % 0x0C00);
      imm.copy(ks.back()->ptr(), sc.data(), sc_bytes);
      for (auto& h : sc) h = uint16_t(0x1C00 + rng() % 0x0C00);
      imm.copy(vs.back()->ptr(), sc.data(), sc_bytes);
    }
    if (any16) {
      k16.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, kv16_bytes));
      v16.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, kv16_bytes));
      // bf16 rows: random sign / mantissa, exponent held near 1 so every value is finite.
      const size_t words = 16u << 20;
      std::vector<uint16_t> h(words + 8);
      std::mt19937 rng(100 + l);
      for (auto& w : h) w = uint16_t((rng() & 0x807F) | (0x3C00 + (rng() % 8) * 0x80));
      for (l0::Mem* m : {k16.back().get(), v16.back().get()})
        for (size_t off = 0; off < kv16_bytes; off += words * 2)
          imm.copy(static_cast<char*>(m->ptr()) + off, h.data() + (off / 2 / words) % 7,
                   std::min(words * 2, kv16_bytes - off));
    }
  }
  const char* dump = std::getenv("PKD_KV_DUMP");
  const bool one_cache = std::getenv("PKD_ONE_CACHE") != nullptr;
  auto slurp = [](const std::string& path, size_t bytes) {
    std::vector<char> b(bytes);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(b.data(), std::streamsize(bytes))) fail("cannot read " + std::to_string(bytes) + " bytes of " + path);
    return b;
  };
  if (dump && any16)
    for (const char* name : {"kv_k.bin", "kv_v.bin"}) {
      const std::vector<char> b = slurp(std::string(dump) + "/" + name, kv16_bytes);
      for (uint32_t l = 0; l < kLayers; ++l) imm.copy((name[3] == 'k' ? k16 : v16)[l]->ptr(), b.data(), kv16_bytes);
    }
  l0::Mem control(ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  // a *ROWS* binary's row table (BATCH_ROWS: 8 words a row, pos 0 / kv base 1 / slot 4): one slot at kv base 0, row m at
  // depth + m - the plain decode's rows
  l0::Mem rows(ctx, l0::MemKind::Shared, size_t(M) * 8 * 4);
  l0::Mem attn_q(ctx, l0::MemKind::Device, size_t(M) * kRow * 4), gate(ctx, l0::MemKind::Device, attn_q.size());
  l0::Mem part(ctx, l0::MemKind::Device, size_t(q_heads) * blocks * M * 258 * 4);
  l0::Mem out(ctx, l0::MemKind::Device, size_t(M) * kRow * 2);
  {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.03f);
    std::vector<float> h(size_t(M) * kRow);
    for (auto& x : h) x = nd(rng);
    if (dump) {
      const std::vector<char> b = slurp(std::string(dump) + "/q_" + std::to_string(depths[0] + 1) + ".bin", size_t(8) * kRow * 4);
      for (uint32_t m = 0; m < M; ++m) std::memcpy(&h[size_t(m) * kRow], b.data() + size_t(m % 8) * kRow * 4, kRow * 4);
    }
    imm.copy(attn_q.ptr(), h.data(), attn_q.size());
    for (auto& x : h) x = nd(rng) * 30.0f;
    imm.copy(gate.ptr(), h.data(), gate.size());
  }
  const bool events = std::getenv("PKD_EVENTS") != nullptr;
  std::unique_ptr<l0::EventPool> pool;
  if (events) pool = std::make_unique<l0::EventPool>(ctx, uint32_t(arms.size()) * kLayers * 8);
  uint32_t evi = 0;
  for (Arm& arm : arms) {
    arm.kernels.reserve((arm.reps + 1) * kLayers);
    if (events) arm.ev.reserve(size_t(arm.reps) * kLayers);
    arm.list = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx));
    const std::string dn = arm.dpas ? (arm.kv8 ? "attn_verify_dpas_kv8" : "attn_verify_dpas")
                                    : (arm.kv8 ? "attn_decode_v2_kv8" : "attn_decode_v2");
    const std::string rn = arm.kv8 ? "attn_reduce_v2_kv8" : "attn_reduce_v2";
    for (uint32_t l0i = 0; l0i < kLayers; ++l0i) {
      const uint32_t l = one_cache ? 0u : l0i;
      for (uint32_t r = 0; arm.dec && r < arm.reps; ++r) {
        arm.kernels.push_back((r > 0 && arm.rep_module ? arm.rep_module : arm.module)->kernel(dn.c_str()));
        l0::Kernel& k = arm.kernels.back();
        if (arm.dpas) {
          ze_kernel_properties_t p{};
          p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
          if (zeKernelGetProperties(k.handle(), &p) != ZE_RESULT_SUCCESS || p.requiredGroupSizeX < 16)
            fail(arm.binary + ": no reqd_work_group_size");
          k.group_size(p.requiredGroupSizeX);
        } else {
          k.group_size(256);
        }
        k.arg_ptr(0, control.ptr());
        k.arg_ptr(1, attn_q.ptr());
        if (arm.kv8) {
          k.arg_ptr(2, k8[l]->ptr()); k.arg_ptr(3, ks[l]->ptr());
          k.arg_ptr(4, v8[l]->ptr()); k.arg_ptr(5, vs[l]->ptr()); k.arg_ptr(6, part.ptr());
          if (arm.rows) k.arg_ptr(7, rows.ptr());
        } else {
          k.arg_ptr(2, k16[l]->ptr()); k.arg_ptr(3, v16[l]->ptr()); k.arg_ptr(4, part.ptr());
          if (arm.rows) k.arg_ptr(5, rows.ptr());
        }
        if (events) arm.ev.emplace_back(*pool, evi++);
        arm.list->launch(k, kv_heads, blocks, 1, events ? &arm.ev.back() : nullptr);
      }
      if (arm.red) {
        arm.kernels.push_back((arm.red_module ? arm.red_module : arm.module)->kernel(rn.c_str()));
        l0::Kernel& k = arm.kernels.back();
        k.group_size(256);
        k.arg_ptr(0, control.ptr()); k.arg_ptr(1, part.ptr());
        k.arg_ptr(2, gate.ptr()); k.arg_ptr(3, out.ptr());
        if (arm.rows) k.arg_ptr(4, rows.ptr());
        arm.list->launch(k, q_heads, M);
      }
    }
    arm.list->close();
  }
  std::vector<std::vector<double>> ts(arms.size());
  auto once = [&](Arm& arm) {
    for (l0::Event& e : arm.ev) e.reset();
    const auto t0 = Clock::now();
    q.execute(*arm.list, &fence);
    fence.wait();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    double d = 0;
    for (l0::Event& e : arm.ev) d += e.duration_us();
    if (!arm.ev.empty()) ts[&arm - arms.data()].push_back(d / 1000.0);
    return ms;
  };
  std::printf("probe_kv8_decode: M %u capacity %u, %u layers per list, %zu arms\n", M, capacity, kLayers, arms.size());
  for (const uint32_t depth : depths) {
    auto* c = control.as<runtime::Control>();
    *c = runtime::Control{};
    c->pos = depth;
    c->n_active = M;
    auto* rw = rows.as<uint32_t>();
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t w = 0; w < 8; ++w) rw[m * 8 + w] = 0;
      rw[m * 8 + 0] = depth + m;
    }
    for (int w = 0; w < 6; ++w)
      for (Arm& arm : arms) once(arm);
    for (auto& t : ts) t.clear();
    const size_t n = arms.size();
    std::vector<std::vector<double>> ms(n), ratio(n);
    for (uint32_t round = 0; round < 11; ++round) {
      std::vector<double> t(n);
      for (size_t i = 0; i < n; ++i) {
        const size_t a = (round + i) % n;
        t[a] = once(arms[a]);
      }
      for (size_t a = 0; a < n; ++a) {
        ms[a].push_back(t[a]);
        ratio[a].push_back(t[a] / t[0]);
      }
    }
    for (size_t a = 0; a < n; ++a) {
      std::sort(ms[a].begin(), ms[a].end());
      std::sort(ratio[a].begin(), ratio[a].end());
      if (events && !ts[a].empty()) {
        std::sort(ts[a].begin(), ts[a].end());
        std::printf("depth %6u M %2u %-48s ts dec %8.3f ms (decode kernels' timestamps, summed)\n", depth, M,
                    arms[a].spec.c_str(), ts[a][ts[a].size() / 2]);
        ts[a].clear();
      }
      const double bytes = double(depth + M) * kv_row * 2 * (arms[a].kv8 ? 1 : 2) * kLayers +
                           (arms[a].kv8 ? double(depth + M) * kv_heads * 2 * 2 * kLayers : 0.0);
      // four products of rows x keys x 256 dims a q head (row m reads depth + m + 1 keys)
      const double flops = 8.0 * 256 * q_heads * (double(depth) * M + double(M) * (M + 1) / 2) * kLayers * arms[a].reps;
      std::printf("depth %6u M %2u %-48s %8.3f ms  %6.1f GB/s  %5.1f TFLOP/s  x arm0 %.4f [%.4f, %.4f]\n", depth, M,
                  arms[a].spec.c_str(), ms[a][5], arms[a].dec ? bytes / ms[a][5] / 1e6 : 0.0,
                  arms[a].dec && arms[a].dpas ? flops / ms[a][5] / 1e9 : 0.0, ratio[a][5], ratio[a].front(),
                  ratio[a].back());
    }
    std::fflush(stdout);
    // The bitwise line: every arm with both halves and no repeats against arm 0, on cleared buffers.
    if (arms[0].dec && arms[0].red && arms[0].reps == 1) {
      auto snap = [&](Arm& arm, std::vector<uint32_t>& words) {
        imm.fill(part.ptr(), 0x7FAFF00Du, part.size());
        imm.fill(out.ptr(), 0xA55AA55Au, out.size());
        once(arm);
        words.resize((part.size() + out.size()) / 4);
        imm.copy(words.data(), part.ptr(), part.size());
        imm.copy(words.data() + part.size() / 4, out.ptr(), out.size());
      };
      std::vector<uint32_t> ref, got;
      snap(arms[0], ref);
      for (size_t a = 1; a < n; ++a) {
        if (!arms[a].dec || !arms[a].red || arms[a].reps != 1) continue;
        snap(arms[a], got);
        size_t bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) bad += ref[i] != got[i];
        std::printf("depth %6u M %2u bitwise %-40s vs arm0: %zu bad words of %zu\n", depth, M, arms[a].spec.c_str(),
                    bad, ref.size());
      }
      std::fflush(stdout);
    }
  }
  return 0;
}
