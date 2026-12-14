#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli/hardware_gate.h"
#include "cli/max_len.h"
#include "cli/stdout_to_stderr.h"
#include "l0/context.h"
#include "loader/qwen3_loader.h"
#include "loader/snapshot.h"
#include "model/qwen3.h"
#include "runtime/qwen3/qwen3_engine.h"
#include "runtime/qwen3/qwen3_sizes.h"

namespace cli::qwen3 {

inline bool is_qwen3(const std::string& path) {
  try {
    const std::string dir = loader::resolve_snapshot(path);
    return loader::is_qwen3_checkpoint(dir);
  } catch (const std::exception&) {
    return false;
  }
}

inline uint32_t settle_max_len(const model::Qwen3Desc& d, model::WeightKind lm_kind, size_t vram_bytes,
                               MaxLenArg arg, bool include_prefill = true, uint32_t slots = 1) {
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  uint32_t len = arg.value;
  if (arg.is_auto) {
    len = runtime::qwen3::fit_max_len(d, lm_kind, vram_bytes, d.trained_max_len, include_prefill, reserve, slots);
    if (len == 0)
      throw std::runtime_error("qwen3-8b does not fit on this card with " + std::to_string(slots) +
                               " slot(s) (need at least 256 context per slot)");
  } else {
    const auto plan = runtime::qwen3::plan_qwen3(d, lm_kind, len, vram_bytes, include_prefill, reserve, slots);
    if (!plan.fits) {
      const uint32_t fits =
          runtime::qwen3::fit_max_len(d, lm_kind, vram_bytes, d.trained_max_len, include_prefill, reserve, slots);
      throw std::runtime_error("qwen3-8b does not fit at --max-len " + std::to_string(len) + " with " +
                               std::to_string(slots) + " slot(s) (needs " + std::to_string(plan.total / 1000000) +
                               " MB, budget " + std::to_string(plan.budget / 1000000) +
                               " MB); use --max-len auto or at most " + std::to_string(fits));
    }
  }
  return len;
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

inline int run_decode(const std::string& path, const std::string& ids_path, MaxLenArg max_len_arg, uint32_t n_gen,
                      bool use_prefill, bool bench, uint32_t bench_depth, uint32_t bench_tg, uint32_t layers_limit,
                      bool force_bf16_head = false) {
  const std::string snap = loader::resolve_snapshot(path);
  const model::Qwen3Desc pre = loader::qwen3_checkpoint_desc(snap, layers_limit);
  const loader::LmHeadForm lm_form =
      (pre.lm_head_kind == model::WeightKind::Int4 || force_bf16_head) ? loader::LmHeadForm::Checkpoint
                                                                        : loader::LmHeadForm::Int8;
  const model::WeightKind active_lm =
      (lm_form == loader::LmHeadForm::Int8) ? model::WeightKind::Int8 : pre.lm_head_kind;

  (void)cli::hardware_gate();
  l0::Context ctx(0);
  const uint32_t max_len = settle_max_len(pre, active_lm, ctx.memory_bytes(), max_len_arg, true);
  std::print(stderr, "qwen3-8b: device ({:.2f} GB), max_len {:d}\n", ctx.memory_bytes() / 1e9, max_len);

  loader::Qwen3LoadedModel model = [&] {
    StdoutToStderr redirect;
    return loader::load_qwen3(ctx, snap, max_len, lm_form, layers_limit);
  }();
  runtime::qwen3::Qwen3Engine engine(ctx, std::move(model), max_len);

  if (bench) {
    const uint32_t depth = bench_depth > 0 ? bench_depth : 512;
    const uint32_t tg = bench_tg > 0 ? bench_tg : 128;
    std::vector<uint32_t> prompt(depth, 100);
    engine.reset();
    engine.prefill(prompt);
    const double pf_ms = engine.last_prefill_ms();
    const double pf_tps = engine.last_prefill_tok_per_s();
    engine.generate(tg);
    std::print("qwen3-8b bench: prefill {:d} tok in {:.1f} ms ({:.1f} tok/s), decode {:d} tok in {:.1f} ms ({:.1f} tok/s)\n",
               depth, pf_ms, pf_tps, tg, engine.last_gen_ms(), engine.last_tok_per_s());
    return 0;
  }

  std::vector<uint32_t> prompt;
  if (!ids_path.empty()) {
    prompt = read_ids_file(ids_path);
  } else {
    prompt = {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198};   // <|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n
  }
  engine.reset();
  if (use_prefill) {
    engine.prefill(prompt);
    std::print(stderr, "prefill: {:d} tokens in {:.1f} ms ({:.1f} tok/s)\n", prompt.size(), engine.last_prefill_ms(),
               engine.last_prefill_tok_per_s());
  } else {
    engine.ingest(prompt);
  }

  const uint32_t n = n_gen > 0 ? n_gen : 32;
  const std::vector<uint32_t> gen = engine.generate(n);
  for (uint32_t id : gen) std::print("{:d}\n", id);
  std::print(stderr, "decode: {:d} tokens in {:.1f} ms ({:.1f} tok/s)\n", gen.size(), engine.last_gen_ms(),
             engine.last_tok_per_s());
  return 0;
}

}  // namespace cli::qwen3
