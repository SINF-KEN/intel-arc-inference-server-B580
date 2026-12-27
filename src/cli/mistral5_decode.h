#pragma once
#include <sys/sysinfo.h>

#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli/hardware_gate.h"
#include "cli/max_len.h"
#include "cli/stdout_to_stderr.h"
#include "l0/context.h"
#include "loader/mistral5_loader.h"
#include "loader/snapshot.h"
#include "model/mistral5.h"
#include "runtime/mistral5/mistral5_engine.h"

namespace cli::mistral5 {

inline size_t ram_budget_bytes(std::string_view value) {
  double gb = 0;
  const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), gb);
  const double bytes = gb * 1e9;
  if (ec != std::errc{} || end != value.data() + value.size() ||
      !(gb == 0 || (bytes >= 1 && bytes < double(SIZE_MAX))))
    throw std::invalid_argument("--ram-gb expects a non-negative number of decimal GB");
  return size_t(bytes);
}

inline bool is_mistral5(const std::string& path) {
  try {
    const std::string dir = loader::resolve_snapshot(path, "params.json");
    return loader::is_mistral5_checkpoint(dir);
  } catch (const std::exception&) {
    return false;
  }
}

inline std::vector<uint32_t> read_ids_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open --ids file: " + path);
  std::vector<uint32_t> out;
  uint32_t v = 0;
  while (f >> v) out.push_back(v);
  if (out.empty()) throw std::runtime_error("--ids file is empty: " + path);
  return out;
}

inline model::M5Options options(const std::string& spec, uint32_t k, uint32_t chunk, bool dpas,
                                bool int8_gate, bool int4_head, uint32_t threads, bool funnel_head = false) {
  if (spec != "off" && spec != "auto" && spec != "mtp")
    throw std::invalid_argument("Mistral 5 supports --spec off, auto or mtp");
  if (spec == "mtp" && (k < 1 || k > 3)) throw std::invalid_argument("Mistral 5 --spec-max must be 1..3");
  if (int4_head && funnel_head)
    throw std::invalid_argument("Mistral 5 cannot combine --m5-int4-head and --m5-funnel-head");
  return {chunk ? chunk : 32, spec == "mtp" ? k : 0, dpas, int8_gate, int4_head, threads, 0, funnel_head};
}

inline int run_plan(const std::string& path, MaxLenArg max_len_arg, model::M5DenseWeights dense_w,
                    uint32_t blocks_limit, model::M5Options opt, size_t ram_budget) {
  const std::string snap = loader::resolve_snapshot(path, "params.json");
  const model::Mistral5Desc d = loader::mistral5_checkpoint_desc(snap, blocks_limit);
  const uint32_t max_len = max_len_arg.is_auto ? 32768u : max_len_arg.value;

  size_t vram_total = 12553216000ULL;
  try {
    l0::Context ctx(0);
    vram_total = ctx.memory_bytes();
  } catch (const std::exception&) {
  }
  struct sysinfo si{};
  const size_t total_ram = (::sysinfo(&si) == 0) ? size_t(si.totalram) * size_t(si.mem_unit) : (32ULL << 30);
  if (!ram_budget) ram_budget = total_ram > (6500ULL << 20) ? (total_ram - (6500ULL << 20)) : (4ULL << 30);

  const model::Mistral5Plan p =
      model::plan_mistral5(d, max_len, vram_total, 1500ULL << 20, ram_budget, dense_w, opt);
  std::print("mistral5 plan: {} blocks ({} GDP, {} DSA, {} MoE, {} dense), dense={}, max_len={}\n"
             "  fits:      {}\n"
             "  VRAM:      fixed {:.2f} GB (lm_head {:.2f}, dense {:.2f}, small {:.2f}, kv/state {:.2f}, scratch {:.2f})\n"
             "             + {} hot experts ({}/layer, {:.2f} GB) / {:.2f} GB budget\n"
             "  Host RAM:  {} warm experts ({}/layer, {:.2f} GB) / {:.2f} GB budget\n"
             "  NVMe tier: {} cold experts (direct shard reads into probationary slots)\n",
             d.blocks.size(), d.gdp_layers, d.dsa_layers, d.moe_layers, d.dense_layers,
             model::m5_dense_weights_name(dense_w), max_len, p.fits ? "yes" : "no",
             p.vram_fixed / 1e9, p.vram_lm_head / 1e9, p.vram_dense / 1e9, p.vram_small / 1e9,
             p.vram_kv_state / 1e9, p.vram_scratch / 1e9, p.vram_experts_total, p.vram_experts_per_layer,
             p.vram_experts / 1e9, p.vram_budget / 1e9, p.ram_experts_total, p.ram_experts_per_layer,
             p.ram_experts / 1e9, p.ram_budget / 1e9, p.nvme_experts_total);
  return p.fits ? 0 : 1;
}

inline int run_decode(const std::string& path, const std::string& ids_path, MaxLenArg max_len_arg, uint32_t n_gen,
                      bool bench, uint32_t bench_depth, uint32_t bench_tg, model::M5DenseWeights dense_w,
                      uint32_t blocks_limit, model::M5Options opt, size_t ram_budget) {
  const std::string snap = loader::resolve_snapshot(path, "params.json");
  const uint32_t max_len = max_len_arg.is_auto ? 32768u : max_len_arg.value;

  (void)cli::hardware_gate();
  l0::Context ctx(0);
  loader::Mistral5LoadedModel model = [&] {
    StdoutToStderr redirect;
    return loader::load_mistral5(ctx, snap, max_len, dense_w, ram_budget, blocks_limit, snap + "m5_profile.bin", opt);
  }();
  runtime::mistral5::Mistral5Engine engine(ctx, std::move(model), max_len);

  if (bench) {
    const uint32_t depth = bench_depth > 0 ? bench_depth : 32;
    const uint32_t tg = bench_tg > 0 ? bench_tg : 64;
    std::vector<uint32_t> prompt(depth, 1000);
    prompt[0] = 1;  // <s>
    engine.reset();
    const auto t0 = std::chrono::steady_clock::now();
    engine.ingest(prompt);
    const double ing_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    engine.generate(tg);
    const auto st = engine.stats();
    const uint64_t total_exp = st.vram_expert_hits + st.host_expert_evals;
    std::print(stderr,
               "mistral5 bench: ingest {} tok in {:.1f} ms ({:.2f} t/s), decode {} tok in {:.1f} ms ({:.2f} t/s)\n"
               "  experts: VRAM hits {} ({:.1f}%), RAM hits {}, NVMe misses {}\n",
               depth, ing_ms, ing_ms > 0.0 ? depth * 1000.0 / ing_ms : 0.0, tg, st.total_gen_ms, st.tok_per_s,
               st.vram_expert_hits, total_exp ? 100.0 * st.vram_expert_hits / total_exp : 0.0,
               st.ram_hits, st.nvme_misses);
    return 0;
  }

  std::vector<uint32_t> prompt;
  if (!ids_path.empty()) {
    prompt = read_ids_file(ids_path);
  } else {
    // <s>[INST]Hello[/INST]
    prompt = {1, 3, 22177, 4};
  }
  engine.reset();
  const auto t0 = std::chrono::steady_clock::now();
  engine.ingest(prompt);
  const double ing_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::print(stderr, "ingest: {} tokens in {:.1f} ms ({:.2f} t/s)\n", prompt.size(), ing_ms,
             ing_ms > 0.0 ? prompt.size() * 1000.0 / ing_ms : 0.0);

  const uint32_t n = n_gen > 0 ? n_gen : 32;
  engine.generate(n, [](uint32_t id) {
    std::print("{:d}\n", id);
    std::fflush(stdout);
  });
  const auto st = engine.stats();
  const uint64_t total_exp = st.vram_expert_hits + st.host_expert_evals;
  std::print(stderr,
             "decode: {} tokens in {:.1f} ms ({:.2f} t/s) | VRAM hits {:.1f}%, RAM hits {}, NVMe misses {}\n",
             n, st.total_gen_ms, st.tok_per_s,
             total_exp ? 100.0 * st.vram_expert_hits / total_exp : 0.0, st.ram_hits, st.nvme_misses);
  return 0;
}

}  // namespace cli::mistral5
