// b70-serve -- the OpenAI-compatible server over the engines of every model it serves, picked by config.json's
// model_type. This file reads the flags into the server's options and runs the checks every model shares; each model's
// start is its own file (mqb/serve/mqb_serve.h).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <nlohmann/json.hpp>

#include "cli/dropped_models.h"
#include "cli/flags.h"
#include "cli/max_len.h"
#include "cli/model_table.h"
#include "cli/prefill_chunk.h"
#include "mqb/serve/mqb_serve.h"
#include "cli/served_name.h"
#include "cli/spec_args.h"
#include "common/enum_reflect.h"
#include "kernels/kernels.h"
#include "mqb/loader/forms/int8_rows.h"
#include "mqb/loader/snapshot.h"
#include "mqb/loader/snapshot_layout.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/serve/memory_plan.h"
#include "server/api_key.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "server/server.h"
#include "mqb/speculation/sessions/session_lookup.h"
#include "mqb/speculation/sessions/session_record.h"
#include "model/registry.h"
#include "server/thinking_sign.h"
#include "server/trace.h"
#include "tokenizer/tokenizer.h"

namespace cli::serve {
namespace {

void usage() {
  std::print(stderr,
             "usage: b70-serve <snapshot-or-repo> [--spec auto|off|mtp|dflash] [--max-num-seqs N]\n"
             "                 [--max-len auto|L] [--parallel auto|1|replica|replica-tp|tp] [--host 0.0.0.0] [--port 8000]\n"
             "                 [--served-model-name NAME]\n"
             "\n"
             "  The model is chosen from the checkpoint's config.json\n"
             "  ({})\n"
             "  and served under the repo id's or the directory's name (--served-model-name gives it another).\n"
             "  Everything else - the device\n"
             "  memory the plan leaves free, the int8 lm_head, the drafter's form, the speculative cost tables,\n"
             "  the tokenizer, the chat template and the generation defaults (the snapshot's) - the engine\n"
             "  decides; what does not fit is refused at startup, naming why. Cards: Intel Arc Pro B70, B65 or\n"
             "  B60; Arc B580 and Intel D270 have experimental support. Two cards must be the same model\n"
             "  with peer access. ZE_AFFINITY_MASK picks which the driver shows.\n"
             "\n"
             "{}{}",
             cli::model_names(model::families(), 3, 3), cli::flags::help<Flags>(18), cli::model_table(model::families()));
}

int run(int argc, char** argv) {
  std::string path;
  Flags f;
  if (!cli::flags::parse(argc, argv, f, path, usage)) {
    usage();
    return 0;
  }
  cli::refuse_dropped_model(path);
  // The compiled device binaries: the compiled-in directory (the Docker image, a build tree) or, in an extracted
  // release tarball, the one beside this executable - resolved once here, so a missing one fails at startup.
  (void)kernels::kernel_dir();
  server::Options options;
  options.host = f.host;
  if (f.port > 65535) throw std::runtime_error("--port is out of range");
  options.port = static_cast<int>(f.port);
  options.log_requests_dir = f.log_requests;
  options.metrics = f.metrics;
  if (const std::string why = server::otlp_refusal(f.metrics, f.otlp_traces_endpoint); !why.empty())
    throw std::runtime_error(why);
  options.otlp_traces_endpoint = f.otlp_traces_endpoint;
  options.prefix_split_last = f.prefix_split_last;
  options.recompute_answers = f.deterministic;
  if (const char* v = std::getenv("B70_LOOP_GUARD")) {   // an experiment switch: the guard is always on otherwise
    const std::string guard = v;
    if (guard != "on" && guard != "off") throw std::runtime_error("B70_LOOP_GUARD=" + guard + ": on or off");
    options.loop_guard = guard == "on";
  }
  {
    const std::string& v = f.reasoning_budget;
    const size_t digits = v.rfind('-', 0) == 0 ? 1 : 0;
    if (v.size() == digits || v.size() > 10 || v.find_first_not_of("0123456789", digits) != std::string::npos ||
        std::stoll(v) < -1)
      throw std::runtime_error("--reasoning-budget expects -1 or a non-negative integer, got '" + v + "'");
    options.reasoning_budget = std::stoll(v);
  }
  {   // --limit-mm-per-prompt (vLLM's flag): '{"image": N}', the most images one request may hold; another kind (video,
      // audio) is taken at 0, as a vLLM command line for an image-only server gives it
    const std::string& v = f.limit_mm_per_prompt.value;
    if (f.limit_mm_per_prompt.given && f.vision == "off")
      throw std::runtime_error("--limit-mm-per-prompt caps a request's images, and the vision tower is off: add "
                               "--vision on");
    const nlohmann::json o = nlohmann::json::parse(v, nullptr, false);
    if (!o.is_object() || !o.contains("image"))
      throw std::runtime_error("--limit-mm-per-prompt expects a JSON object such as '{\"image\": 16}', got '" + v +
                               "'");
    for (const auto& [kind, n] : o.items())
      if (kind != "image" && !(n.is_number_unsigned() && n.get<uint64_t>() == 0))
        throw std::runtime_error("--limit-mm-per-prompt: this server reads images only, not " + kind +
                                 "; give '{\"image\": N}' (another kind at 0)");
    const nlohmann::json& n = o.at("image");
    if (!n.is_number_unsigned() || n.get<uint64_t>() > UINT32_MAX)
      throw std::runtime_error("--limit-mm-per-prompt: \"image\" expects a whole number of images, got " + n.dump());
    options.image_limit = n.get<uint32_t>();
  }
  {   // the override's presence_penalty replaces the built-in loop default (generation_defaults checks the JSON)
    const nlohmann::json o = nlohmann::json::parse(f.override_generation_config, nullptr, false);
    options.override_presence = o.is_object() && o.contains("presence_penalty");
  }
  if (f.max_queued_requests.given) {
    options.queue_depth = f.max_queued_requests.value;
    options.queue_full_429 = true;
  }
  options.request_timeout_s = f.request_timeout;
  options.api_keys = server::api_keys_setting(f.api_key.given ? std::optional(f.api_key.value) : std::nullopt,
                                              std::getenv("B70_API_KEY"),
                                              f.api_keys.given ? std::optional(f.api_keys.value) : std::nullopt,
                                              std::getenv("B70_API_KEYS_FILE"));
  cli::MaxLenArg max_len_arg = cli::parse_max_len(f.max_len);
  // The engine decides these - the device memory the plan leaves free (mqb::serve::kDefaultReserveGb), the request queue
  // (server::Options::queue_depth, unless --max-queued-requests sets it) and the served name (cli::served_name, from
  // the model).
  const size_t mem_reserve = size_t(mqb::serve::kDefaultReserveGb * 1e9);
  // system RAM, not VRAM; auto by default (cli/prefix_cache_size.h).
  const bool prefix_auto = f.prefix_cache_gb == "auto";
  const uint32_t prefix_cache_gb = prefix_auto ? 0 : cli::flags::parse_u32("--prefix-cache-gb", f.prefix_cache_gb);
  (void)cli::parse_spec(f.spec);
  if (!f.kv_cache.empty()) (void)cli::parse_kv_cache_arg(f.kv_cache);
  (void)cli::prefill_chunk_asked(f.prefill_chunk);
  if (f.max_num_seqs.value == 0) throw std::runtime_error("--max-num-seqs 0 would serve no request");
  // --prefix-cache-disk: the directory and its cap are checked before the model loads.
  if (f.prefix_cache_disk.empty() && f.prefix_cache_disk_gb != "auto")
    throw std::runtime_error("--prefix-cache-disk-gb caps the disk tier, which is off without --prefix-cache-disk; "
                             "give --prefix-cache-disk DIR with it, or drop it");
  if (!f.prefix_cache_disk.empty()) {
    if (!prefix_auto && prefix_cache_gb == 0)
      throw std::runtime_error("--prefix-cache-disk needs the prefix cache in RAM - its entries reach the disk from it and come "
                               "back through it; give --prefix-cache-gb auto or N, or drop --prefix-cache-disk");
    if (const std::string why = mqb::mnemosyne::disk_dir_problem(f.prefix_cache_disk); !why.empty()) throw std::runtime_error(why);
    std::string dir = std::filesystem::absolute(f.prefix_cache_disk).lexically_normal().string();
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    const uint64_t free_bytes = mqb::mnemosyne::disk_free_bytes(dir), held = mqb::mnemosyne::disk_held_bytes(dir);
    uint64_t cap = 0;
    if (f.prefix_cache_disk_gb == "auto") {
      cap = mqb::mnemosyne::auto_disk_cap(free_bytes, held);
      if (cap == 0)
        throw std::runtime_error(std::format("--prefix-cache-disk: {} has {:.1f} GB free and holds {:.1f} GB of entries; free "
                                             "space there, name another directory, or set --prefix-cache-disk-gb N",
                                             dir, double(free_bytes) / 1e9, double(held) / 1e9));
      options.prefix_disk.cap_why =
          cap == mqb::mnemosyne::kAutoDiskCapMax
              ? std::format("auto: {:d} GiB at most, of the {:.0f} GB the filesystem can give it",
                            mqb::mnemosyne::kAutoDiskCapMax >> 30, double(free_bytes + held) / 1e9)
              : std::format("auto: half of the {:.0f} GB the filesystem can give it", double(free_bytes + held) / 1e9);
    } else {
      const uint32_t gb = cli::flags::parse_u32("--prefix-cache-disk-gb", f.prefix_cache_disk_gb);
      if (gb == 0) throw std::runtime_error("--prefix-cache-disk-gb 0 would store nothing; drop --prefix-cache-disk to turn the tier off");
      cap = uint64_t(gb) << 30;
      options.prefix_disk.cap_why = "explicit";
      if (cap > free_bytes + held)
        std::print(stderr, "warning: --prefix-cache-disk-gb {:d} is more than {} can hold ({:.0f} GB free and in use by entries); "
                           "writes stop when it is full\n", gb, dir.c_str(), double(free_bytes + held) / 1e9);
    }
    // The lock last, once the cap is valid: a refused flag says so whoever holds the directory.
    if (const std::string why = mqb::mnemosyne::disk_dir_lock(dir); !why.empty()) throw std::runtime_error(why);
    options.prefix_disk.dir = dir;
    options.prefix_disk.cap_bytes = size_t(cap);
    // The checkpoint as resolved (an HF repo id becomes its snapshot, whose path names the revision), its files (a
    // local directory keeps its path when weights are exported into it again) and what else changes the numbers an
    // entry holds.
    const std::string snapshot = mqb::loader::resolve_snapshot(path);
    options.prefix_disk.model = std::filesystem::weakly_canonical(snapshot).string();
    options.prefix_disk.model += std::format(" files {:016x}", mqb::mnemosyne::disk_snapshot_hash(snapshot));
    options.prefix_disk.model += mqb::mnemosyne::disk_flags_identity(
        f.prefill_backend.given ? std::string(common::enum_name(f.prefill_backend.value)) : std::string(),
        f.deterministic);
    // The build: another build may compute other numbers for the same ids, so its entries go to a namespace of their
    // own and an upgrade needs no cleanup: this build's files age out under the cap.
    options.prefix_disk.model += std::format(" build {:016x}", mqb::mnemosyne::disk_build_hash(kernels::kernel_dir()));
  }
  if (options.host.empty()) throw std::runtime_error("--host must not be empty");
  options.served_model = f.served_model_name.empty() ? cli::served_name(path) : f.served_model_name;
  // the Messages API's thinking signatures: this install's key and the signed blocks' ids in the server's persistent
  // state - the disk tier's directory where there is one (its prunes touch only their own namespace folders), else
  // ${XDG_STATE_HOME:-~/.local/state}/b70; a shared key file is checked before the load
  if (!options.prefix_disk.dir.empty()) {
    options.thinking_dir = options.prefix_disk.dir + "/thinking";
  } else {
    const char* xdg = std::getenv("XDG_STATE_HOME");
    const char* home = std::getenv("HOME");
    const std::string base = xdg != nullptr && *xdg != '\0' ? xdg : std::string(home != nullptr ? home : "") + "/.local/state";
    options.thinking_dir = base + "/b70/thinking";
  }
  if (!f.thinking_key_file.empty()) {
    if (const std::string why = server::ThinkingSigner::key_file_problem(f.thinking_key_file); !why.empty())
      throw std::runtime_error(why);
    options.thinking_key_file = f.thinking_key_file;
  }
  // system_fingerprint: the export and the flags that change the ids a request gets (the sums, the drafts, the
  // defaults, the image tower and the image sizes and count it takes), as given; the server adds how the model sits on
  // the cards (parallel_desc). A model argument that does not resolve is refused with its reason by the load below.
  const std::string digest = [&path] {
    try {
      return server::export_digest(mqb::loader::resolve_snapshot(path));
    } catch (const std::exception&) {
      return std::string();
    }
  }();
  if (!digest.empty()) {
    const auto given = [](const auto& a) {
      if constexpr (std::is_same_v<std::remove_cvref_t<decltype(a.value)>, std::string>)
        return a.given ? a.value : std::string();
      else if constexpr (std::is_enum_v<std::remove_cvref_t<decltype(a.value)>>)
        return a.given ? std::string(common::enum_name(a.value)) : std::string();
      else
        return a.given ? std::to_string(a.value) : std::string();
    };
    options.fingerprint_setup = {
        {"export", digest},
        {"parallel", common::enum_name(f.parallel)},
        {"max-num-seqs", std::to_string(f.max_num_seqs.value)},
        {"max-len", f.max_len},
        {"kv-cache", f.kv_cache},
        {"prefill-backend", given(f.prefill_backend)},
        {"prefill-chunk", given(f.prefill_chunk)},
        {"spec", f.spec},
        {"spec-max", given(f.spec_max)},
        {"draft-model", given(f.draft_model)},
        {"session-lookup", f.session_lookup ? "on" : "off"},
        {"prefix-split-last", f.prefix_split_last ? "on" : "off"},
        {"reasoning-budget", f.reasoning_budget},
        {"override-generation-config", f.override_generation_config},
        {"vision", f.vision},
        {"vision-max-pixels", given(f.vision_max_pixels)},
        {"vision-min-pixels", given(f.vision_min_pixels)},
        {"limit-mm-per-prompt", given(f.limit_mm_per_prompt)},
    };
  }
  // GET /health answers 503 from here until the model is loaded and the server takes the port over (port 0, a test's
  // any port, has nothing to hand over).
  server::LoadingListener loading(options);
  if (options.port != 0) {
    if (!loading.start())
      throw std::runtime_error("failed to bind http://" + options.host + ":" + std::to_string(options.port));
    mqb::serve::g_loading = &loading;
  }
  // --session-record: set the recorder up before the device (the directory and its refusals first, as the
  // device-free refusals above), then one startup line.
  if (f.session_record || f.session_lookup) {
    const std::string snap = mqb::loader::resolve_snapshot(path);
    const std::string vocab = mqb::speculation::SessionRecord::vocab_id(mqb::loader::tokenizer_file(snap));
    if (f.session_record)
      options.session_recorder = std::make_shared<mqb::speculation::SessionRecord>(vocab, path);
    if (f.session_lookup) {
      options.session_lookup = std::make_shared<mqb::speculation::SessionLookup>(vocab,
          [tok = std::shared_ptr<tok::Tokenizer>{}, path = mqb::loader::tokenizer_file(snap)](const std::string& text) mutable {
            if (!tok) tok = std::make_shared<tok::Tokenizer>(path);
            return tok->encode(text, false, /*replace_invalid_utf8=*/true);
          });
    } else {
      const auto& recorder = *options.session_recorder;
      std::print(stderr, "session record: recording to {} ({:d} sessions, {:.1f} MB)\n", recorder.dir(),
                 recorder.sessions(), recorder.recording_bytes() / 1e6);
    }
  }
  mqb::serve::Start s{.f = f, .path = path, .options = options, .max_len = max_len_arg, .reserve = mem_reserve,
          .prefix_auto = prefix_auto, .prefix_cache_gb = prefix_cache_gb};
  return mqb::serve::serve(s);
}

}  // namespace
}  // namespace cli::serve

int main(int argc, char** argv) {
  try {
    return cli::serve::run(argc, argv);
  } catch (const std::exception& error) {
    std::print(stderr, "b70-serve: {}\n", error.what());
    return 1;
  }
}
