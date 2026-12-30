// b70-decode: one request on a copy of a model of the registry (cli/family_decode.h), on one card or tensor parallel's
// two. Three modes:
//
//   b70-decode <snapshot-or-repo> --ids <file> --n <N> [--spec mtp|dflash|auto] [--dump-taps <file>]
//   b70-decode <snapshot-or-repo> --bench [--depth 4096 | --prefill-length N[,N...]] [--tg 256]
//   b70-decode <snapshot-or-repo> --profile [--depth 4096] [--steps 32]
//
// --ids <file> --n <N> beside --bench runs both on one load, the ids first. A model that does not write has the --bench
// alone (cli/reader_bench.h).
//
// stdout is the machine-readable channel and carries nothing but the answer: one generated id per line in `--ids`
// mode, the markdown rows in `--bench` mode, the tables in `--profile` mode. Everything else - the device, the loader's
// report, the timings - goes to stderr, so `b70-decode … --ids p.ids --n 32 > out` is a file of ids.
//
// There is no tokenizer here: ids in, ids out. tools/oracle/tokenize.py turns text into an `--ids` file.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli/bench_prompt.h"
#include "cli/card_memory.h"
#include "cli/decode_flags.h"
#include "cli/dropped_models.h"
#include "cli/family_decode.h"
#include "cli/flags.h"
#include "cli/hardware_gate.h"
#include "cli/max_len.h"
#include "cli/model_table.h"
#include "cli/n_gram_location.h"
#include "cli/parallel_auto.h"
#include "cli/pipeline_args.h"
#include "cli/prefill_chunk.h"
#include "cli/reader_bench.h"
#include "cli/spec_args.h"
#include "cli/stdout_to_stderr.h"
#include "cli/tap_dump.h"
#include "common/enum_reflect.h"
#include "kernels/kernels.h"
#include "mqb/loader/snapshot.h"
#include "model/registry.h"
#include "mqb/serve/family_copy.h"
#include "mqb/serve/family_drafter.h"
#include "mqb/prefill/prefill_backend.h"

namespace {

using cli::decode::Flags;
using cli::flags::Arg;

void usage() {
  std::print(
      stderr,
      "usage: b70-decode <snapshot-or-repo> --ids <file> --n <N> [--spec mtp|dflash|auto]\n"
      "                                     [--max-len 16384|auto] [--parallel auto|1|tp]\n"
      "       b70-decode <snapshot-or-repo> [--ids <file> --n <N>] --bench [--prefill-length N[,N...]] [--tg N]\n"
      "       b70-decode <snapshot-or-repo> --profile [--depth D] [--steps N]\n"
      "\n"
      "  ids in, ids out (no tokenizer: tools/oracle/tokenize.py turns text into an --ids file);\n"
      "  stdout is one generated id per line, everything else goes to stderr. The model is chosen\n"
      "  from the checkpoint's config.json\n"
      "  ({}).\n"
      "  The device memory the plan leaves free is the engine's,\n"
      "  as b70-serve. Cards: Intel Arc Pro B70, B65 or B60; Arc B580 and Intel D270 have\n"
      "  experimental support. Two cards must be the same model with peer access. ZE_AFFINITY_MASK\n"
      "  picks which the driver shows.\n"
      "\n"
      "  <snapshot-or-repo>  a snapshot directory, or an HF repo id resolved against the local\n"
      "                 cache ($HF_HOME or ~/.cache/huggingface). Never downloads.\n"
      "{}{}",
      cli::model_names(model::families(), 3, 3), cli::flags::help<Flags>(17), cli::model_table(model::families()));
}

using cli::StdoutToStderr;

std::vector<uint32_t> read_ids(const std::string& path, uint32_t vocab) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open --ids file '" + path + "'");
  std::vector<uint32_t> ids;
  std::string w;
  while (f >> w) {
    const uint32_t id = cli::flags::parse_u32("--ids file '" + path + "'", w);
    // rows past the tokenizer's ids exist in the embedding table; past the table the gather would leave it
    if (id >= vocab)
      throw std::runtime_error("--ids file '" + path + "': id " + std::to_string(id) +
                               " is outside the vocabulary (" + std::to_string(vocab) +
                               " rows)");
    ids.push_back(id);
  }
  if (!f.eof()) throw std::runtime_error("--ids file '" + path + "' is not whitespace-separated ids");
  if (ids.empty()) throw std::runtime_error("--ids file '" + path + "' is empty");
  return ids;
}

// --prefill-length N or a,b,...: the lengths, each above 0 (0: not given); `name` the flag (--audio-seconds' list too).
std::vector<uint32_t> prefill_lengths(const Arg<std::string>& arg, const char* name = "--prefill-length") {
  std::vector<uint32_t> v;
  if (!arg.given) return v;
  for (size_t at = 0; at <= arg.value.size();) {
    const size_t comma = std::min(arg.value.find(',', at), arg.value.size());
    v.push_back(cli::flags::parse_u32(name, arg.value.substr(at, comma - at)));
    at = comma + 1;
  }
  return v;
}

// Everything about the flags that can be said before the model is looked for.
void check_flags(const Flags& f) {
  const auto refuse = [](bool wrong, const char* why) {
    if (wrong) throw std::runtime_error(why);
  };
  const bool ids = !f.ids.empty();
  refuse(int(ids && !f.bench) + int(f.bench) + int(f.profile) != 1, "exactly one of --ids, --bench and --profile (--ids "
                                                                    "beside --bench runs before it, on one load)");
  refuse(f.n.given && !ids, "--n belongs to --ids; --bench sizes its run with --depth and --tg, --profile with --depth and "
                            "--steps");
  refuse(ids && !f.n.given, "--ids needs --n");
  refuse(ids && f.n.value == 0, "--n 0 would generate nothing");
  refuse(!f.dump_taps.empty() && (!ids || f.bench), "--dump-taps takes --ids and --n, no --bench");
  refuse(f.tg.given && !f.bench, "--tg belongs to --bench; --ids sizes its run with --n and --profile with --depth and "
                                 "--steps");
  refuse(f.bench && f.tg.value == 0, "--tg 0 would time nothing");
  refuse(f.steps.given && !f.profile, "--steps belongs to --profile; --bench sizes its run with --depth and --tg, --ids "
                                      "with --n");
  refuse(f.profile && f.steps.value == 0, "--steps 0 would profile nothing");
  refuse(f.depth.given && !f.bench && !f.profile, "--depth belongs to --bench and --profile; --ids sizes its run with --n");
  refuse((f.bench || f.profile) && f.depth.value == 0, "--depth 0 would ingest nothing; --bench and --profile both measure "
                                                       "a step at a context depth");
  refuse(f.prefill_length.given && !f.bench, "--prefill-length belongs to --bench; --ids sizes its run with --n and "
                                             "--profile with --depth and --steps");
  refuse(f.prefill_length.given && f.depth.given, "--prefill-length and --depth are exclusive: the prefilled ids are the "
                                                  "depth");
  refuse(std::ranges::contains(prefill_lengths(f.prefill_length), 0u), "--prefill-length 0 would prefill nothing");
  refuse(f.requests.given && !f.profile, "--requests belongs to --profile: --ids and --bench run one request");
  refuse(f.requests.value == 0 || f.requests.value > model::kMostRequests, "--requests: at least 1, and no more than a copy holds");
  (void)cli::parse_max_len(f.max_len.value);
  (void)cli::prefill_chunk_asked(f.prefill_chunk);
  if (!f.kv_cache.empty()) (void)cli::parse_kv_cache_arg(f.kv_cache);
  cli::refuse_replica_in_decode({.mode = f.parallel});   // two requests at once is b70-serve's
  // a file that cannot be read is named before a model is loaded for it
  if (ids)
    for (const std::string& file : f.dump_taps.empty() ? std::vector{f.ids} : cli::split_list(f.ids))
      (void)read_ids(file, UINT32_MAX);
}

// A model that does not write answers through b70-serve; here its reads are timed.
int run_reader(const model::ModelFamily& family, const cli::Checkpoint& checkpoint, const Flags& f) {
  const model::FamilyInfo& info = family.info();
  const std::string name(info.name);
  if (!f.bench)
    throw std::runtime_error(name + " writes no text: b70-serve answers its requests, and b70-decode runs its --bench "
                                    "(--prefill-length a,b,... or --audio-seconds a,b,...)");
  if (f.spec.given || !f.kv_cache.empty()) throw std::runtime_error(name + " drafts nothing and keeps no K/V cache: drop --spec and --kv-cache");
  cli::ReaderBenchArgs a;
  a.reserve = size_t(mqb::serve::kDefaultReserveGb * 1e9);
  a.ask.pass = f.prefill_backend.value == mqb::prefill::PrefillBackend::L0Int8 ? model::PromptPass::L0Int8 : model::PromptPass::L0;
  if (!std::ranges::contains(info.passes, a.ask.pass)) throw std::runtime_error(name + " has no such prompt pass");
  a.ask.chunk_rows = mqb::serve::chunk_rows(info, a.ask.pass, f.prefill_chunk);
  a.lengths = prefill_lengths(f.prefill_length);
  if (a.lengths.empty()) a.lengths = {200, 1024, 4096};
  a.audio_seconds = prefill_lengths(f.audio_seconds, "--audio-seconds");
  const char* const profile = std::getenv("B70_PREFILL_PROFILE");
  a.launches = profile != nullptr && std::string_view(profile) == "2";
  cli::check_parallel(f.parallel, *info.settings);
  (void)cli::hardware_gate(cli::Parallel::One);
  cli::set_card_memory(*info.settings, cli::Parallel::One);
  return cli::run_reader_bench(family, checkpoint, a);
}

// The model of the checkpoint at `path`, as its family runs it.
int run_family(const std::string& path, const Flags& f) {
  const cli::Checkpoint checkpoint(mqb::loader::resolve_snapshot(path));
  const model::ModelFamily* const family = model::family_of(checkpoint.facts());
  if (!family)
    throw std::runtime_error(std::format("{}: this build runs no model of its kind (its config: architecture '{}', "
                                         "model_type '{}')", path, checkpoint.facts().architecture,
                                         checkpoint.facts().model_type));
  const model::FamilyInfo& info = family->info();
  const std::string name(info.name);
  if (!info.writes) return run_reader(*family, checkpoint, f);
  if (f.audio_seconds.given) throw std::runtime_error("--audio-seconds times an audio encoder; " + name + " has none");
  const bool taps = !f.dump_taps.empty();

  cli::FamilyDecodeArgs a;
  a.reserve = size_t(mqb::serve::kDefaultReserveGb * 1e9);
  a.max_len = cli::parse_max_len(f.max_len.value);
  const bool int8_pass = f.prefill_backend.value == mqb::prefill::PrefillBackend::L0Int8;
  a.ask.pass = int8_pass ? model::PromptPass::L0Int8 : model::PromptPass::L0;
  if (!std::ranges::contains(info.passes, a.ask.pass)) throw std::runtime_error(name + " has no such prompt pass");
  a.ask.kv = mqb::serve::kv_form(info, a.ask.pass, f.kv_cache);
  a.ask.deterministic = false;
  a.ask.chunk_rows = mqb::serve::chunk_rows(info, a.ask.pass, f.prefill_chunk);
  a.ask.weights_cache = f.weights_cache;
  const std::array<model::CopyAsk::Option, 3> given{{
      {"ram-gb", f.ram_gb.given ? std::string_view(f.ram_gb.value) : ""},
      {"host-experts", f.host_experts.value != "auto" ? std::string_view(f.host_experts.value) : ""},
      {"n-gram-location", common::enum_name(f.n_gram_location.value)}}};
  for (const model::CopyAsk::Option& o : given)
    if (!o.value.empty() && o.value != "auto" && !std::ranges::contains(info.options, o.name))
      throw std::runtime_error("--" + std::string(o.name) + " is no option of " + name);
  const std::vector<model::CopyAsk::Option> options = mqb::serve::model_options(info, given);
  a.ask.options = options;
  // the drafter whose rows are written says which layers they are taken behind; it drafts nothing
  a.drafter = mqb::serve::family_drafter(info, taps && !f.spec.given ? "dflash" : f.spec.value, f.draft_model.value,
                                  f.spec_max.given ? std::optional(f.spec_max.value) : std::nullopt);
  a.drafter.into(a.ask);
  a.ask.requests = f.requests.value;
  if (taps) {
    if (!a.drafter.kind || !mqb::speculation::wants_taps(a.drafter.kind->number()))
      throw std::runtime_error("--dump-taps writes the rows a block drafter reads: --spec dflash, or mtp where the "
                               "model's own drafter reads them");
    for (const std::string& ids : cli::split_list(f.ids)) a.taps_of.push_back(read_ids(ids, info.vocab));
    a.taps_to = cli::split_list(f.dump_taps);
    if (a.taps_of.size() != a.taps_to.size()) throw std::runtime_error("--dump-taps names one output file a --ids file");
  } else if (!f.ids.empty()) {
    a.ids = read_ids(f.ids, info.vocab);
  }
  a.n = f.n.value;
  if (f.bench) {
    a.lengths = prefill_lengths(f.prefill_length);
    if (a.lengths.empty()) a.lengths = {f.depth.value};
    a.bench_ids = cli::bench_ids(std::ranges::max(a.lengths), cli::kBenchPrompt, info.vocab);
    a.tg = f.tg.value;
  }
  if (f.profile) a.bench_ids = cli::bench_ids(f.depth.value, cli::kBenchPrompt, info.vocab), a.profile_steps = f.steps.value;

  cli::check_parallel(f.parallel, *info.settings);
  const cli::Hardware hw = cli::hardware_gate(f.parallel);
  const cli::Parallel mode = cli::resolve_parallel(f.parallel, *info.settings, hw.cards, a.ask.requests, hw.no_peer);
  a.cards = cli::split_of(mode);
  cli::set_card_memory(*info.settings, mode);
  return cli::run_family_decode<StdoutToStderr>(*family, checkpoint, a);
}

int run(int argc, char** argv) {
  std::string path;
  Flags f;
  if (!cli::flags::parse(argc, argv, f, path, usage)) {
    usage();
    return 0;
  }
  cli::refuse_dropped_model(path);
  check_flags(f);
  // The compiled device binaries: the compiled-in directory (the Docker image, a build tree) or, in an extracted
  // release tarball, the one beside this executable - resolved once here, so a missing one fails at startup.
  (void)kernels::kernel_dir();
  return run_family(path, f);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::print(stderr, "b70-decode: {}\n", e.what());
    return 1;
  }
}
