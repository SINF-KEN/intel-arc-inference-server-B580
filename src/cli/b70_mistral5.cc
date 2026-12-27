// b70-mistral5: fast-rebuild CLI for Mistral 5 Nano on Arc B580 (links only the 5 m5_* kernels).
#include <chrono>
#include <cstdint>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli/mistral5_decode.h"
#include "tokenizer/tokenizer.h"

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::print(stderr,
                 "usage: b70-mistral5 <model-dir> [--plan] [--bench] [--prompt <text>] [--n <N>]\n"
                 "                    [--dense-weights int8|int4] [--max-len <L>] [--layers <B>]\n"
                 "                    [--spec off|mtp] [--spec-max K] [--prefill-chunk 1..64] [--prefill-backend l0|l0-int8]\n"
                 "                    [--m5-int4-head] [--m5-funnel-head] [--m5-int8-gate] [--m5-cpu-threads N]\n"
                 "                    [--effort low|high|max] [--ram-gb <G>]\n"
                 "                    [--profile <file>] [--dump-profile <file>] [--ignore-eos]\n");
      return 1;
    }
    std::string path = argv[1];
    std::string spec = "off", backend = "l0";
    bool int4_head = false, funnel_head = false, int8_gate = false;
    uint32_t drafts = 3, chunk = 32, threads = 0;
    bool plan = false, bench = false, ignore_eos = false, calibrate = false;
    std::string prompt_text = "Write a concise Python implementation of quicksort and explain its time complexity.";
    std::string effort = "low";
    std::string profile_in, profile_out;
    uint32_t n_gen = 128;
    uint32_t max_len = 8192;
    uint32_t blocks_lim = 0;
    size_t ram_budget = 0;
    model::M5DenseWeights dw = model::M5DenseWeights::Int8;

    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      auto next = [&](const char* f) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string(f) + " needs a value");
        return argv[++i];
      };
      if (a == "--plan") plan = true;
      else if (a == "--spec") spec = next("--spec");
      else if (a == "--spec-max") drafts = uint32_t(std::stoul(next("--spec-max")));
      else if (a == "--prefill-chunk") chunk = uint32_t(std::stoul(next("--prefill-chunk")));
      else if (a == "--prefill-backend") backend = next("--prefill-backend");
      else if (a == "--m5-cpu-threads") threads = uint32_t(std::stoul(next("--m5-cpu-threads")));
      else if (a == "--m5-int4-head") int4_head = true;
      else if (a == "--m5-funnel-head") funnel_head = true;
      else if (a == "--m5-int8-gate") int8_gate = true;
      else if (a == "--bench") bench = true;
      else if (a == "--ignore-eos") ignore_eos = true;
      else if (a == "--calibrate") calibrate = true;
      else if (a == "--prompt") prompt_text = next("--prompt");
      else if (a == "--effort") effort = next("--effort");
      else if (a == "--profile") profile_in = next("--profile");
      else if (a == "--dump-profile") profile_out = next("--dump-profile");
      else if (a == "--n") n_gen = uint32_t(std::stoul(next("--n")));
      else if (a == "--max-len") max_len = uint32_t(std::stoul(next("--max-len")));
      else if (a == "--layers") blocks_lim = uint32_t(std::stoul(next("--layers")));
      else if (a == "--ram-gb") ram_budget = cli::mistral5::ram_budget_bytes(next("--ram-gb"));
      else if (a == "--dense-weights") {
        std::string v = next("--dense-weights");
        if (v == "int4") dw = model::M5DenseWeights::Int4;
        else if (v == "int8") dw = model::M5DenseWeights::Int8;
        else throw std::runtime_error("--dense-weights must be int8 or int4");
      } else {
        throw std::runtime_error("unknown flag: " + a);
      }
    }

    if (backend != "l0" && backend != "l0-int8") throw std::invalid_argument("invalid --prefill-backend");
    const auto opt = cli::mistral5::options(spec, drafts, chunk, backend == "l0-int8", int8_gate, int4_head, threads, funnel_head);
    if (plan) {
      return cli::mistral5::run_plan(path, cli::MaxLenArg{false, max_len}, dw, blocks_lim, opt, ram_budget);
    }

    const std::string snap = loader::resolve_snapshot(path, "params.json");
    tok::Tokenizer tokenizer(snap + "tekken.json");
    const std::string formatted =
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"" + effort + "\"}[/MODEL_SETTINGS][INST]" + prompt_text + "[/INST]";
    const std::vector<uint32_t> ids = tokenizer.encode(formatted, false, true);
    std::print(stderr, "prompt ({} tokens): {}\n", ids.size(), prompt_text);

    l0::Context ctx(0);
    loader::Mistral5LoadedModel model =
        loader::load_mistral5(ctx, snap, max_len, dw, ram_budget, blocks_lim, profile_in, opt);
    runtime::mistral5::Mistral5Engine engine(ctx, std::move(model), max_len);

    if (calibrate) {
      // Multi-domain calibration sweep (code, math, systems, prose, JSON) in one load
      const std::vector<std::string> cal_prompts = {
          "Write a concise Python implementation of quicksort and explain its time complexity.",
          "Prove that there are infinitely many prime numbers and give a short numerical example.",
          "Explain how Linux virtual memory page tables and TLB shootdowns work in a multi-core CPU.",
          "Write a Rust function to parse a JSON object with nested arrays and return a Result.",
          "Summarize the economic causes and consequences of the 1970s stagflation in three paragraphs.",
          "Write a SQL query using window functions to rank monthly sales per region and compute running totals.",
      };
      const auto c0 = std::chrono::steady_clock::now();
      uint32_t total_toks = 0;
      for (size_t pi = 0; pi < cal_prompts.size(); ++pi) {
        engine.reset();
        const std::string fmt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"" + effort +
                                "\"}[/MODEL_SETTINGS][INST]" + cal_prompts[pi] + "[/INST]";
        const auto cids = tokenizer.encode(fmt, false, true);
        engine.ingest(cids);
        total_toks += uint32_t(cids.size());
        for (uint32_t i = 0; i < n_gen; ++i) {
          const uint32_t tok = engine.pending();
          if (tok == 2) break;
          ++total_toks;
          if (i + 1 < n_gen) engine.step(tok);
        }
        std::print(stderr, "calibrate: prompt {}/{} done ({} cumulative tokens)\n", pi + 1, cal_prompts.size(),
                   total_toks);
      }
      const double cal_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
      const std::string out_path = profile_out.empty() ? (snap + "m5_profile.bin") : profile_out;
      engine.save_profile(out_path);
      std::print(stderr, "mistral5: calibrated {} tokens in {:.1f} s ({:.1f} t/s) -> {}\n", total_toks, cal_s,
                 total_toks / std::max(cal_s, 1e-6), out_path);
      return 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    engine.ingest(ids);
    const double ing_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::print(stderr, "ingest: {} tok in {:.1f} ms ({:.2f} t/s)\n", ids.size(), ing_ms,
               ing_ms > 0.0 ? ids.size() * 1000.0 / ing_ms : 0.0);

    // Reset phase stats right before timed decode so phase breakdown measures steady-state decode!
    engine.reset_stats();
    uint32_t generated = 0;
    const auto g0 = std::chrono::steady_clock::now();
    while (generated < n_gen) {
      const auto burst = generated + 1 == n_gen ? std::vector<uint32_t>{engine.pending()}
                                                : engine.step_many(n_gen - generated - 2);
      bool stop = false;
      for (uint32_t tok : burst) {
        if (!ignore_eos && tok == 2) {
          stop = true;
          break;
        }
        ++generated;
        if (!bench) {
          std::print("{}", tokenizer.decode({tok}, false));
          std::fflush(stdout);
        }
      }
      if (stop) break;
    }
    const double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();
    if (!bench) std::print("\n");

    const auto st = engine.stats();
    const double tps = (st.steps > 0 && gen_ms > 0.0) ? double(st.steps) * 1000.0 / gen_ms : 0.0;
    const uint64_t total_exp = st.vram_expert_hits + st.host_expert_evals;
    std::print(stderr,
               "decode: {} tok ({} steps) in {:.1f} ms ({:.2f} t/s, {:.2f} ms/tok)\n"
               "  phases/tok: stepA_gpu_sync={:.2f} ms, cpu_fetch={:.2f} ms, cpu_avx512={:.2f} ms, tail_lm_head={:.2f} ms\n"
               "  experts:    VRAM hits {:.1f}% ({}/{}), RAM hits {}, NVMe misses {}\n",
               generated, st.steps, gen_ms, tps, st.steps ? gen_ms / double(st.steps) : 0.0,
               st.stepA_sync_ms, st.cpu_fetch_ms, st.cpu_compute_ms, st.tail_sync_ms,
               total_exp ? 100.0 * st.vram_expert_hits / total_exp : 0.0,
               st.vram_expert_hits, total_exp, st.ram_hits, st.nvme_misses);

    if (st.drafted) std::print(stderr, "  MTP: {} accepted of {} drafted\n", st.accepted, st.drafted);
    if (!profile_out.empty()) {
      engine.save_profile(profile_out);
      std::print(stderr, "mistral5: saved expert frequency profile to {}\n", profile_out);
    }
    return 0;
  } catch (const std::exception& e) {
    std::print(stderr, "b70-mistral5: {}\n", e.what());
    return 1;
  }
}
