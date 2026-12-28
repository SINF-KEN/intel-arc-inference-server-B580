// Muse Glimmer 1.5 end to end on one card (runtime::muse::MuseEngine): the release's checkpoint, a prompt's ids a
// token at a time through the captured step, then greedy ids from the card's own control block, timed.
//
//   muse_decode_test <snapshot> <prompt.ids> [gen] [expected ids ...]
//
// The prompt runs through MuseEngine::prefill (MUSE_STEPPED=1, or MUSE_GOLDEN: one id a decode step). Prints the
// prompt's time and ids a second (MUSE_PROFILE=1: first a profiled pass's device time by kernel family), the first 16 generated ids and the
// decode's ms a token in blocks of 128 (the global layers' attention grows with the position); with expected ids, fails unless the generated ones start with
// them. Exits 77 (skip) when the snapshot is not there. MUSE_GOLDEN=<muse_ref.py run's --out> compares the residual
// stream after the embedding and after each layer, every prompt row, with the reference's `embed` / `resid.L<i>`:
// the share of bf16 words that differ and the worst row's cosine, a diagnostic (it fails nothing).
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "l0/context.h"
#include "loader/safetensors.h"
#include "runtime/muse/muse_engine.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <snapshot> <prompt.ids> [gen] [expected ids ...]\n", argv[0]);
    return 2;
  }
  const std::string snap = argv[1];
  if (!std::filesystem::exists(snap + "/config.json")) {
    std::printf("muse_decode_test: no checkpoint at %s - skipped\n", snap.c_str());
    return 77;
  }
  std::vector<uint32_t> ids;
  {
    std::ifstream f(argv[2]);
    for (uint32_t x; f >> x;) ids.push_back(x);
  }
  if (ids.empty()) {
    std::fprintf(stderr, "muse_decode_test: no ids in %s\n", argv[2]);
    return 2;
  }
  const uint32_t gen = argc > 3 ? uint32_t(std::atoi(argv[3])) : 8;
  std::vector<uint32_t> want;
  for (int i = 4; i < argc; ++i) want.push_back(uint32_t(std::atoi(argv[i])));

  l0::Context ctx(0);
  const char* golden = std::getenv("MUSE_GOLDEN");
  const uint32_t max_len = std::max<uint32_t>(8192u, uint32_t(ids.size()) + gen + 64u);
  runtime::muse::MuseEngine e(ctx, snap, max_len, golden != nullptr);
  const uint32_t H = e.desc().hidden, NL = e.desc().layers;
  std::vector<std::vector<uint16_t>> taps;
  std::printf("loaded %u layers, %.2f GB of weights in %.2f s (%.2f GB/s)\n", e.desc().layers,
              double(e.weight_bytes()) / 1e9, e.load_seconds(), double(e.weight_bytes()) / 1e9 / e.load_seconds());
  if (std::getenv("MUSE_PROFILE")) std::fputs(e.load_profile().c_str(), stdout);
  uint32_t next = 0;
  const bool stepped = golden || std::getenv("MUSE_STEPPED");
  auto t0 = std::chrono::steady_clock::now();
  if (stepped) {
    for (uint32_t p = 0; p < ids.size(); ++p) {
      next = e.step(ids[p], p);
      if (golden) taps.push_back(e.taps());
    }
  } else if (std::getenv("MUSE_PROFILE")) {
    // the pass profiled (its time includes the events'), then the unprofiled pass timed below
    std::map<std::string, double> prof;
    double ps = 0;
    e.prefill(ids, &ps, &prof);
    double sum = 0;
    for (const auto& [f, us] : prof) sum += us;
    std::printf("prefill profile (%zu ids, device time by family; the profiled pass %.3f s):\n", ids.size(), ps);
    for (const auto& [f, us] : prof) std::printf("  %-18s %9.1f ms  %5.1f%%\n", f.c_str(), us / 1e3, 100 * us / sum);
    std::printf("  %-18s %9.1f ms\n", "sum", sum / 1e3);
    t0 = std::chrono::steady_clock::now();
    next = e.prefill(ids);
  } else {
    next = e.prefill(ids);
  }
  const double pt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("prompt (%s): %zu ids in %.3f s, %.1f ids a second\n", stepped ? "one id a step" : "prefill",
              ids.size(), pt, double(ids.size()) / pt);
  if (golden) {
    loader::MappedFile f(golden);
    uint64_t hlen = 0;
    std::memcpy(&hlen, f.data(), 8);
    const uint8_t* base = f.data() + 8 + hlen;
    const auto entries = loader::SafetensorsSet::parse_header(f.data(), f.size());
    auto find = [&](const std::string& n) -> const uint16_t* {
      for (const auto& [name, t] : entries)
        if (name == n) return reinterpret_cast<const uint16_t*>(base + t.begin);
      return nullptr;
    };
    for (uint32_t i = 0; i <= NL; ++i) {
      const std::string name = i == 0 ? "embed" : "resid.L" + std::to_string(i - 1);
      const uint16_t* g = find(name);
      if (!g) {
        std::printf("%s: not in the golden file\n", name.c_str());
        continue;
      }
      size_t diff = 0;
      double worst = 1;
      for (size_t r = 0; r < ids.size(); ++r) {
        double dot = 0, a2 = 0, b2 = 0;
        for (uint32_t k = 0; k < H; ++k) {
          const uint16_t ours = taps[r][size_t(i) * H + k], theirs = g[r * H + k];
          diff += ours != theirs;
          const double a = common::bf16_to_f32(ours), b = common::bf16_to_f32(theirs);
          dot += a * b;
          a2 += a * a;
          b2 += b * b;
        }
        worst = std::min(worst, dot / std::sqrt(a2 * b2));
      }
      std::printf("%-9s %6.2f%% of words differ, worst row cosine %.6f\n", name.c_str(),
                  100.0 * double(diff) / double(ids.size() * H), worst);
    }
  }
  {
    // the first decision's top five
    const std::vector<float> lg = e.logits();
    std::vector<uint32_t> ix(lg.size());
    for (uint32_t i = 0; i < ix.size(); ++i) ix[i] = i;
    std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
    std::printf("first decision:");
    for (int i = 0; i < 5; ++i) std::printf(" %u (%.4f)", ix[i], lg[ix[i]]);
    std::printf("\n");
  }
  double total = 0;
  std::vector<uint32_t> out{next};
  for (uint32_t done = 1; done < gen;) {
    const uint32_t n = std::min(128u, gen - done);
    double sec = 0;
    const std::vector<uint32_t> more = e.generate(n, &sec);
    out.insert(out.end(), more.begin(), more.end());
    std::printf("decode: positions %zu..%zu at %.2f ms a token\n", ids.size() + done - 1, ids.size() + done + n - 2,
                1e3 * sec / n);
    total += sec;
    done += n;
  }
  if (std::getenv("MUSE_PROFILE")) {
    // one profiled decode step after generation so profiling never perturbs the generated ids above
    std::map<std::string, double> prof;
    e.profile_step(prof);
    double sum = 0;
    for (const auto& [f, us] : prof) sum += us;
    std::printf("decode profile (one step at position %zu, device time by family):\n", ids.size() + out.size() - 1);
    for (const auto& [f, us] : prof) std::printf("  %-18s %8.3f ms  %5.1f%%\n", f.c_str(), us / 1e3, 100 * us / sum);
    std::printf("  %-18s %8.3f ms\n", "sum", sum / 1e3);
  }
  std::printf("ids:");
  for (size_t i = 0; i < out.size() && i < 16; ++i) std::printf(" %u", out[i]);
  std::printf(out.size() > 16 ? " ...\n" : "\n");
  if (gen > 1) std::printf("decode: %.2f ms a token over %u tokens\n", 1e3 * total / (gen - 1), gen - 1);
  for (size_t i = 0; i < want.size(); ++i)
    if (i >= out.size() || out[i] != want[i]) {
      std::fprintf(stderr, "muse_decode_test: id %zu is %u, expected %u\n", i, i < out.size() ? out[i] : 0, want[i]);
      return 1;
    }
  return 0;
}
