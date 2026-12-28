// The PLE table's reads from the drive (loader/qwen4exp_ple_reader.h) without a GPU: batches of `batch` random
// positions (16 rows each, q4_ple_ids over random tokens) issued and collected one after another for `seconds`, the
// row cache off (a few rows), so every row is a read. Prints rows/s, the batch's collect time p50 / p99 / p99.9 and
// the reader's counters. batch 1 at 16 threads is a decode step's read, batch 4096 at 64 a prompt chunk's.
// Usage: build/tools/probe/probe_ple_reads [snapshot] [threads 64] [batch 1] [seconds 10]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "loader/qwen4exp_ple.h"
#include "loader/qwen4exp_ple_hash.h"
#include "loader/qwen4exp_ple_reader.h"
#include "loader/snapshot.h"
#include "model/qwen4exp.h"

int main(int argc, char** argv) {
  const std::string arg = argc > 1 ? argv[1] : "urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ";
  const unsigned threads = argc > 2 ? unsigned(std::stoul(argv[2])) : loader::kQ4PleReaderThreads;
  const size_t batch = argc > 3 ? std::stoul(argv[3]) : 1;
  const double seconds = argc > 4 ? std::stod(argv[4]) : 10.0;
  const loader::Q4PleHost h(loader::q4_ple_dir(loader::resolve_snapshot(arg)));
  std::string dev;
  const bool rot = loader::q4_ple_rotational(h.q_path(0), &dev);
  loader::Q4PleReader rd(h, threads, 8);
  const model::Qwen4ExpDesc& d = model::qwen4exp();
  const auto mult = loader::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed);
  std::mt19937 rng(1);
  std::vector<uint64_t> ids(batch * h.heads());
  std::vector<uint8_t> dst(ids.size() * h.dim());
  std::vector<double> ms;
  const auto t0 = std::chrono::steady_clock::now();
  const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  while (since() < seconds) {
    for (size_t p = 0; p < batch; ++p) {
      const auto row = loader::q4_ple_ids(rng() % d.vocab, rng() % d.vocab, rng() % d.vocab, mult, h.sizes, h.offsets);
      std::copy(row.begin(), row.end(), ids.begin() + p * h.heads());
    }
    const auto b0 = std::chrono::steady_clock::now();
    rd.collect(rd.issue(ids.data(), batch, dst.data()));
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count());
  }
  const double s = since();
  std::sort(ms.begin(), ms.end());
  const auto pct = [&](double f) { return ms[std::min(ms.size() - 1, size_t(f * double(ms.size())))]; };
  const loader::Q4PleReader::Counters c = rd.counters();
  std::printf("%s (%s%s): %u threads, batch %zu positions (%zu rows): %zu batches in %.1f s, %.0f rows/s, %.0f reads/s; "
              "batch p50 / p99 / p99.9 %.3f / %.3f / %.3f ms\n%s\n",
              h.dir.c_str(), dev.c_str(), rot ? ", rotational" : "", threads, batch, ids.size(), ms.size(), s,
              double(c.rows) / s, double(c.reads) / s, pct(0.5), pct(0.99), pct(0.999), rd.line().c_str());
  return 0;
}
