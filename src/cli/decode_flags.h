#pragma once
// b70-decode's flags (cli/flags.h: each member is its flag, its default and its --help text).
#include <cstdint>
#include <string>

#include "cli/flags.h"
#include "cli/n_gram_location.h"
#include "cli/pipeline_args.h"   // cli::Parallel
#include "mqb/prefill/prefill_backend.h"

namespace cli::decode {

using cli::flags::Arg;
using cli::flags::Help;
using cli::flags::Section;
struct Flags {
  [[=Help("<file>", "whitespace-separated token ids")]] std::string ids;
  [[=Help("<N>", "ids to generate, greedily; t/s on stderr")]] Arg<uint32_t> n;
  [[=Help("S", "off, mtp (the model's own head), dflash (a drafter with a checkpoint of its own:\n"
               "--draft-model, else the model's from the HF cache) or auto (that one where it is\n"
               "downloaded, else the head).")]]
  Arg<std::string> spec{"off"};   // a developer tool: the plain step unless asked
  [[=Help("K", "the proposer's cap (see --spec).", "the most")]] Arg<uint32_t> spec_max;
  [[=Help("PATH", "--spec dflash's drafter: a snapshot directory or an HF repo id.")]]
  Arg<std::string> draft_model;
  // 16384 stays the default here, so bench rows stay comparable; `auto` plans the largest max_len that
  // fits, as b70-serve's default does.
  [[=Help("L", "KV cache and RoPE capacity. auto finds the largest length that fits.")]]
  Arg<std::string> max_len{"16384"};
  [[=Help("P", "auto: two cards (tp) wherever two usable ones are there and the model runs\n"
               "on two, else one card. 1: one card. tp: every layer split over two cards.")]]
  cli::Parallel parallel = cli::Parallel::Auto;
  [[=Help("auto|gpu|cpu", "where a model keeps experts in host memory, how they are served: auto picks per step from a\n"
              "startup measurement (default), gpu reads them over PCIe into the card, cpu\n"
              "computes them on the CPU.")]]
  Arg<std::string> host_experts{"auto"};
  [[=Help("GB", "Mistral 5: cap the embedding and experts in pinned host memory, in decimal GB (0: no cap).")]]
  Arg<std::string> ram_gb{"0"};
  [[=Help("", "where a model's n-gram table is kept (the table below names the models): ssd reads its\n"
              "rows from the model's ple-int8/ folder on its drive as each step needs them (wants a\n"
              "fast NVMe), ram pins it in host memory (the same output), auto: ram on more than one\n"
              "card where host memory holds it, else ssd; the start says which.")]]
  Arg<cli::NGramLocation> n_gram_location{cli::NGramLocation::Auto};
  [[=Help("DIR", "keep the repacked weights in DIR, about the checkpoint's own size. The first load writes\n"
                 "them; a later load of the same checkpoint and layout reads them instead of repacking.\n"
                 "Off without it; a model that answers no chat route loads without it.")]]
  std::string weights_cache;
  [[=Section("\ndeveloper (benchmarks and profiles):\n"),
    =Help("", "ingest --depth synthetic ids, then time --tg generated ones; a markdown row\non stdout. With --ids and --n:"
              " the greedy ids first, then the bench, on one load.")]]
  bool bench = false;
  [[=Help("D", "--bench / --profile: synthetic ids of context before decoding.")]] Arg<uint32_t> depth{4096};
  [[=Help("N", "--bench: ids to generate and time.")]] Arg<uint32_t> tg{256};
  [[=Help("N", "--bench only, exclusive with --depth: read N synthetic ids; the second row\n"
               "printed is the prompt pass's. A comma list (4096,32768):\n"
               "each length on one load, in that order, from the loaded state. One untimed\n"
               "pass of the first and its --tg ids run before them.")]]
  Arg<std::string> prefill_length;
  [[=Help("S", "a model that takes sound, --bench only: a seeded noise clip of S seconds (a comma list:\n"
               "10,60,600), its encode on the card, then the pass with the clip heading the\n"
               "state at 1 and 16 questions.")]]
  Arg<std::string> audio_seconds;
  [[=Help("auto|4k|8k|16k|N", "the prompt pass's positions per chunk. auto is the planner's pick for\n"
                              "the model, context and prompt pass; a width (4k, 8k, 16k, or rows) plans that\n"
                              "scratch and is refused when the model's prompt-pass binaries are not built that\n"
                              "wide or the plan does not fit. A wider chunk reads each weight slab fewer times\n"
                              "and takes the VRAM of the expert cache or the context.", "auto")]]
  Arg<std::string> prefill_chunk;
  [[=Help("", "read --depth synthetic ids and write --steps rounds behind them, each launch timed\n"
              "on its card: the prompt pass's times and each list's of the rounds per kernel and\n"
              "per layer, then every launch of a step's list (never a bench row).")]]
  bool profile = false;
  [[=Help("N", "--profile: the rounds timed.")]] Arg<uint32_t> steps{32};
  [[=Help("N", "--profile: so many requests write at once, each behind --depth ids of its own.")]]
  Arg<uint32_t> requests{1};
  [[=Help("FILE", "with --ids and --n: a plain greedy run that writes FILE\n"
                  "(<corpus>__<label>.taps.safetensors): what the model's block drafter (--spec\n"
                  "dflash, or mtp; --draft-model) reads of every position (the prompt's last 2048\n"
                  "and each generated one), the head's top 64 logits and their log-sum-exp - the\n"
                  "input of an offline drafter acceptance measurement. --ids and --dump-taps take\n"
                  "comma-separated lists, one output a prompt.")]]
  std::string dump_taps;
  [[=Section("\nnumber formats:\n"),
    =Help("bf16|int8", "the KV cache's form; int8 halves it.", "bf16")]]
  std::string kv_cache;   // empty: the model's choice
  [[=Help("",
          "the prompt pass: bf16, or int8, which is faster and less exact (how much: the\n"
          "table below). A model whose int8 pass needs it also gets --kv-cache int8.",
          "l0")]]
  Arg<mqb::prefill::PrefillBackend> prefill_backend;
};

}  // namespace cli::decode
