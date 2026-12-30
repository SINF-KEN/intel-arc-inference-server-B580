// b70-serve's start for a model of the registry (mqb/serve/mqb_serve.h).
#include "mqb/serve/mqb_serve.h"

#include "common/host_memory.h"
#include "mqb/serve/vram_bars.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <thread>

#include <nlohmann/json.hpp>

#include "cli/card_memory.h"
#include "cli/hardware_gate.h"
#include "cli/host_adapters.h"
#include "cli/parallel_auto.h"
#include "cli/pipeline_args.h"
#include "cli/drafter_origin.h"
#include "cli/serve_lines.h"
#include "cli/serve_memory.h"
#include "cli/serve_reconfigure.h"
#include "cli/stop_on_signal.h"   // SIGINT / SIGTERM: the stop on a thread, a second signal exits
#include "cli/tok_adapter.h"
#include "common/card_fault.h"
#include "common/enum_reflect.h"
#include "mqb/loader/snapshot.h"
#include "mqb/loader/snapshot_layout.h"
#include "model/registry.h"
#include "mqb/media_tower/start.h"
#include "mqb/serve/family_copy.h"
#include "mqb/serve/family_drafter.h"
#include "mqb/serve/generation_config.h"
#include "mqb/serve/host_table.h"
#include "mqb/serve/mqb_served.h"
#include "server/openai.h"
#include "server/update_check.h"

namespace mqb::serve {

server::LoadingListener* g_loading = nullptr;

namespace {

// The model's word on the flags only some take.
cli::serve::ModelFlags flags_of(const model::FamilyInfo& info) {
  // image parts come with chat requests
  cli::serve::ModelFlags m{.model = info.name, .writes = info.writes, .chat = info.chat, .pictures = info.chat && info.media};
  static const std::array<const char*, 3> kOptions{"--host-experts", "--ram-gb", "--n-gram-location"};
  for (const char* const flag : kOptions)
    if (std::ranges::contains(info.options, std::string_view(flag + 2))) m.takes.push_back(flag);
  return m;
}

// A file with as many ids that is another model's cuts some texts otherwise, and nothing else would say so.
void check_tokenizer(const std::string& path, const model::FamilyInfo& info) {
  if (info.tokenizer_text.empty()) return;
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open '" + path + "'");
  const nlohmann::json file = nlohmann::json::parse(input, nullptr, /*allow_exceptions=*/false);
  const std::function<bool(const nlohmann::json&)> holds = [&](const nlohmann::json& v) {
    if (v.is_string()) return v.get_ref<const std::string&>().find(info.tokenizer_text) != std::string::npos;
    return (v.is_object() || v.is_array()) && std::ranges::any_of(v, holds);
  };
  if (!file.is_object() || !file.contains("pre_tokenizer") || !holds(file.at("pre_tokenizer")))
    throw std::runtime_error(std::format("'{}' is not {}'s tokenizer.json: its pre-tokenizer has no {}. Serve a snapshot that "
                                         "ships the model's own", path, info.name, info.tokenizer_text));
}

// The copies of a start: the cards of each, in rank order. All are views of the first card's Level Zero context, so the
// prefix cache's pinned host memory is device-visible to every card.
struct Copies {
  cli::Parallel mode = cli::Parallel::One;
  std::vector<std::unique_ptr<l0::Context>> all{};
  std::vector<std::vector<l0::Context*>> of{};
  std::vector<uint32_t> devices{};   // Level Zero's number of each of `all`
  uint32_t count() const { return uint32_t(of.size()); }
  uint32_t split() const { return uint32_t(of[0].size()); }   // the cards that share a copy
  std::string tag(uint32_t c) const {                          // how a line names copy `c`
    return count() == 1 ? "" : std::format(" ({} {:d})", split() > 1 ? "pair" : "card", c);
  }
};
Copies open_copies(cli::Parallel mode, const cli::Hardware& hw) {
  if (mode == cli::Parallel::ReplicaTp) cli::require_four_devices_for_pairs(hw.cards);
  if (mode == cli::Parallel::Tp) cli::require_two_devices_for_tp(hw.cards);
  if (mode == cli::Parallel::Replica) cli::require_two_devices_for_replica(hw.cards);
  std::vector<std::vector<uint32_t>> at;   // the cards' numbers
  if (mode == cli::Parallel::ReplicaTp)
    for (const cli::CardPair& p : hw.pairs) at.push_back({p[0], p[1]});
  else if (mode == cli::Parallel::Tp) at = {{cli::active_pair[0], cli::active_pair[1]}};
  else if (mode == cli::Parallel::Replica) at = {{cli::active_pair[0]}, {cli::active_pair[1]}};
  else at = {{cli::active_pair[0]}};
  Copies c{.mode = mode};
  for (const std::vector<uint32_t>& cards : at) {
    c.of.emplace_back();
    c.devices.insert(c.devices.end(), cards.begin(), cards.end());
    for (const uint32_t card : cards)
      c.of.back().push_back(c.all.emplace_back(c.all.empty() ? std::make_unique<l0::Context>(card)
                                                             : std::make_unique<l0::Context>(*c.all[0], card)).get());
    for (l0::Context* const a : c.of.back())
      for (l0::Context* const b : c.of.back())
        if (a != b && !a->can_access_peer(*b))
          throw std::runtime_error("the cards cannot access each other's memory (zeDeviceCanAccessPeer), and cards that "
                                   "share a model write into each other's: it needs the P2P-capable kernel and the cards "
                                   "under one root complex (docs/01-hardware.md)");
  }
  return c;
}

uint32_t copies_of(cli::Parallel mode) { return mode == cli::Parallel::Replica || mode == cli::Parallel::ReplicaTp ? 2 : 1; }

// Refuses more requests than the model's copies hold in a mode; auto: than they hold on all the cards a machine may have.
void check_requests(const model::FamilyInfo& info, cli::Parallel mode, uint32_t requests) {
  const uint32_t each = info.requests_a_card, copies = copies_of(mode);
  if (mode == cli::Parallel::Replica && requests < copies)
    throw std::runtime_error("--parallel replica runs a request on each card: --max-num-seqs 2 at least; one request at a "
                             "time is --parallel auto");
  if (const uint32_t most = each * (mode == cli::Parallel::Auto ? 4 : cli::split_of(mode) * copies); requests > most)
    throw std::runtime_error(std::format("--max-num-seqs {:d}: --parallel {} runs at most {:d} requests of {} at once ({:d} a "
                                         "card: {:d} on two cards, {:d} on four)", requests, common::enum_name(mode), most,
                                         info.name, each, 2 * each, 4 * each));
}

}  // namespace

std::vector<uint32_t> eos_ids(const std::string& snapshot_dir, const mqb::chat::Sampling& model) {
  try {
    return server::generation_eos_ids(generation_config(snapshot_dir, model).values);   // an integer or a list
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(error.what());
  }
}

server::Sampling generation_defaults(const std::string& snapshot_dir, const mqb::chat::Sampling& model,
                                     const cli::serve::Flags& f) {
  const GenerationConfig config = generation_config(snapshot_dir, model);
  server::Sampling s;
  const bool over = !f.override_generation_config.empty();
  try {
    s = server::generation_sampling(config.values);
    if (over) s = server::override_generation(s, nlohmann::json::parse(f.override_generation_config));
  } catch (const nlohmann::json::parse_error& error) {
    throw std::runtime_error(std::string("--override-generation-config is not JSON: ") + error.what());
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(error.what());
  }
  const std::string& file = config.source;
  const std::string source = file + (over ? " + --override-generation-config" : "");
  if (s.greedy) {
    std::print(stderr, "sampling defaults: greedy ({})\n",
               over ? "no temperature above 0 in " + file + " or --override-generation-config" : file + " does not sample");
  } else {
    std::print(stderr, "sampling defaults: temperature {:.2f}, top-p {:.2f}, top-k {:d}", s.temperature, s.top_p,
               s.top_k);
    if (s.min_p != 0.0f) std::print(stderr, ", min-p {:.2f}", s.min_p);
    if (s.repetition_penalty != 1.0f) std::print(stderr, ", repetition penalty {:.2f}", s.repetition_penalty);
    if (s.presence_penalty != 0.0f) std::print(stderr, ", presence penalty {:.2f}", s.presence_penalty);
    if (s.frequency_penalty != 0.0f) std::print(stderr, ", frequency penalty {:.2f}", s.frequency_penalty);
    std::print(stderr, " ({}; a request's own fields win, \"temperature\": 0 is greedy)\n", source);
  }
  return s;
}

int listen_until_stopped(server::Server& server, const server::Options& options) {
  // Ctrl-C / SIGTERM: every request stops at its next decode step or prompt chunk, then the listener; a second one
  // exits at once.
  // A lost card (common/card_fault.h): the same stop, each request ended with the fault as its error, then exit code 1.
  const common::FaultHandler on_fault([&server] { server.fault(); });
  // A stop that waits for work that never ends: the engines bound a step at 30 s and a prompt pass at 120 s.
  const auto listening = std::make_shared<std::atomic<bool>>(true);
  const cli::StopOnSignal on_signal([&server, listening](int) {
    std::thread([listening] {
      std::this_thread::sleep_for(std::chrono::seconds(130));
      if (!*listening) return;
      std::print(stderr, "FATAL: a request is still running 130 s after the stop signal; the process ends without "
                         "freeing the cards' memory\n");
      common::exit_faulted();
    }).detach();
    server.stop();
  });
  if (g_loading != nullptr) g_loading->stop();
  g_loading = nullptr;
  server::start_update_check();   // a background thread: one line when a newer release is out, else nothing
  const bool listened = server.listen();
  *listening = false;
  if (!listened)
    throw std::runtime_error("failed to bind http://" + options.host + ":" +
                             std::to_string(options.port));
  return 0;
}

int serve(Start& s) {
  const cli::serve::Flags& f = s.f;
  server::Options& options = s.options;
  // ---- the model and every flag that can be judged without a card
  const std::string dir = mqb::loader::resolve_snapshot(s.path);
  const cli::Checkpoint checkpoint(dir);
  const model::ModelFamily* const family = model::family_of(checkpoint.facts());
  if (!family)
    throw std::runtime_error(std::format("{}: this build serves no model of its kind (its config: architecture '{}', "
                                         "model_type '{}')", s.path, checkpoint.facts().architecture,
                                         checkpoint.facts().model_type));
  const model::FamilyInfo& info = family->info();
  const std::string name(info.name);
  if (info.chat) options.chat_format = &model::chat_format(info.settings->chat_format);
  if (info.settings->sampling.presence) options.presence = *info.settings->sampling.presence;
  for (const std::string& line : cli::serve::check_flags(f, flags_of(info))) std::print(stderr, "{}\n", line);
  cli::check_before_load(s.max_len, info.trained_context, /*require_quantum=*/true);

  model::CopyAsk ask;
  const bool int8_pass = f.prefill_backend.given && f.prefill_backend.value == prefill::PrefillBackend::L0Int8;
  ask.pass = int8_pass ? model::PromptPass::L0Int8 : model::PromptPass::L0;
  if (!std::ranges::contains(info.passes, ask.pass)) throw std::runtime_error(name + " has no such prompt pass");
  ask.kv = kv_form(info, ask.pass, f.kv_cache);
  ask.deterministic = f.deterministic;
  ask.chunk_rows = chunk_rows(info, ask.pass, f.prefill_chunk);
  ask.weights_cache = f.weights_cache;
  const std::array<model::CopyAsk::Option, 3> given{{
      {"ram-gb", f.ram_gb.given ? std::string_view(f.ram_gb.value) : ""},
      {"host-experts", f.host_experts.value != "auto" ? std::string_view(f.host_experts.value) : ""},
      {"n-gram-location", common::enum_name(f.n_gram_location.value)}}};
  std::vector<model::CopyAsk::Option> own_options = model_options(info, given);
  ask.options = own_options;
  // the files its requests hold: image parts where --vision asks for them, and what the model's own routes take
  const auto given_pixels = [](const auto& flag) { return flag.given ? std::optional<uint64_t>(flag.value) : std::nullopt; };
  media_tower::Start files(*family, checkpoint.facts(),
                     {.vision = f.vision,
                      .max_pixels = f.vision != "off" ? f.vision_max_pixels.value : given_pixels(f.vision_max_pixels),
                      .min_pixels = given_pixels(f.vision_min_pixels),
                      .sidecar = f.vision_sidecar,
                      .sidecar_device = f.vision_device.given ? std::optional(f.vision_device.value) : std::nullopt});
  ask.media = !files.units().empty();
  if (!options.prefix_disk.dir.empty()) options.prefix_disk.model += files.identity();
  const std::unique_ptr<model::Routes> routes =
      family->routes(checkpoint.facts(), files.units());
  const FamilyDrafter drafter = family_drafter(info, info.writes ? f.spec : "off", f.draft_model.value, f.spec_max.given ? std::optional(f.spec_max.value) : std::nullopt);
  drafter.into(ask);
  uint32_t requests = f.max_num_seqs.value;
  if (f.parallel == cli::Parallel::Replica && !f.max_num_seqs.given) requests = 2;
  // the runs one call of the prompt pass reads side by side: they share no memory that a lone one would use
  if (!info.writes && !f.max_num_seqs.given) requests = info.requests_a_card * copies_of(f.parallel);
  cli::check_parallel(f.parallel, *info.settings);
  check_requests(info, f.parallel, requests);

  // ---- the snapshot's other files, once every flag stands
  if (info.writes) options.eos_ids = eos_ids(dir, info.settings->sampling);
  const std::string tokenizer_path = mqb::loader::tokenizer_file(dir);
  check_tokenizer(tokenizer_path, info);
  TokAdapter tokenizer(tokenizer_path);
  std::unique_ptr<mqb::chat::TemplateIface> chat_template;   // none where the format renders without one
  if (!info.chat || options.chat_format->facts.renders) chat_template = std::make_unique<NoTemplate>();
  else chat_template = std::make_unique<TemplateAdapter>(dir);
  // the sampler masks at the tokenizer's count, the greedy argmax at the head's rows
  if (const uint32_t ids = tokenizer.vocab_used(); ids > info.vocab_used)
    throw std::runtime_error(std::format("'{}' defines {:d} ids, more than the {:d} rows of {}'s head: not this "
                                         "model's tokenizer", tokenizer_path, ids, info.vocab_used, name));
  else if (ids < info.vocab_used)
    std::print(stderr, "note: '{}' defines {:d} ids, {}'s head has {:d} rows\n", tokenizer_path, ids, name, info.vocab_used);
  if (!options.log_requests_dir.empty()) std::filesystem::create_directories(options.log_requests_dir);
  std::print(stderr, "model: {} from {}\n", name, dir);
  if (int8_pass) std::print(stderr, "{}\n", cli::int8_prefill_text(*info.settings));
  if (info.writes) options.sampling_defaults = generation_defaults(dir, info.settings->sampling, f);

  // ---- the cards and the mode
  const cli::Hardware hw = cli::hardware_gate(f.parallel);
  const cli::Parallel mode = cli::resolve_parallel(f.parallel, *info.settings, hw.cards, requests, hw.no_peer);
  check_requests(info, mode, requests);
  cli::set_card_memory(*info.settings, mode);   // before any card memory is asked for
  const Copies cards = open_copies(mode, hw);
  const uint32_t split = cards.split(), copies = cards.count();
  cli::serve::disk_namespace(options, mode);

  // ---- every copy's plan before any is loaded: a start that does not fit is refused before its minutes of load
  std::vector<std::vector<size_t>> memory(copies);
  for (uint32_t c = 0; c < copies; ++c)
    for (const l0::Context* card : cards.of[c]) memory[c].push_back(card->memory_bytes());
  const auto drafts = [&](const model::CopyAsk& a, uint32_t n) { return drafter.bytes(*family, checkpoint.facts(), a, n); };
  if (ask.media) {
    std::vector<size_t> free = least_left(*family, checkpoint.facts(), ask, requests, memory, drafts, s.reserve, s.max_len);
    files.place(free);
    files.connect(cards.devices);
  }
  const auto plan = [&] {
    return plan_copies(*family, checkpoint.facts(), ask, requests, memory, drafts, files.bytes(), s.reserve, s.max_len);
  };
  std::vector<CopyPlan> plans = plan();
  settle_table(*family, checkpoint.facts(), own_options, plans, {.on = info.writes, .is_auto = s.prefix_auto, .gib = s.prefix_cache_gb}, plan);

  // ---- what the start chose by itself
  const uint64_t host_free = common::host_memory().available;
  // ---- the load
  std::vector<std::unique_ptr<MqbServed>> served;
  std::vector<ServedCopy*> each;
  std::vector<MqbServed::Drafter> drafters;
  if (drafter.kind) drafters.push_back({.kind = drafter.kind, .path = drafter.path, .most = drafter.most});
  const bool own_text = info.writes && f.spec != "off";   // a request's own earlier text drafts beside any drafter
  cli::serve::Started st{.model = name, .writes = info.writes, .chat_format = info.chat ? std::string(options.chat_format->facts.name) : "", .mode = mode,
             .requests = 0, .max_len_given = !s.max_len.is_auto, .eos = options.eos_ids};
  size_t later = 0;   // the host memory the shares take once they run
  for (uint32_t c = 0; c < copies; ++c) {
    const auto t0 = std::chrono::steady_clock::now();
    served.push_back(std::make_unique<MqbServed>(cards.of[c], *family, *info.settings, checkpoint.facts(),
                                                      plans[c].ask, plans[c].spare));
    MqbServed& m = *served.back();
    m.draft_with(drafters, own_text);
    m.warm();
    each.push_back(&m);
    for (uint32_t r = 0; r < split; ++r) {
      const model::FamilyCard::Memory b = m.copy().share(r).memory();
      std::print(stderr, "{}{}, card {:d} of {:d}: weights {:.2f} GB, kv {:.2f} GB, state {:.2f} GB, scratch {:.2f} GB\n",
                 name, cards.tag(c), r, split, b.weights / 1e9, b.kv / 1e9, b.state / 1e9, b.scratch / 1e9);
    }
    std::print(stderr, "load{}: {:.1f} s\n", cards.tag(c),
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const ServedCopy::Pages pages = m.pages();
    const model::CopyAsk& a = plans[c].ask;
    if (s.max_len.is_auto && info.writes)
      std::print(stderr, "{}\n", cli::serve::max_len_line(cards.tag(c), m.max_len(), s.reserve, info.trained_context));
    const std::vector<size_t> beside = drafts(a, split);
    size_t in_host = 0;
    for (uint32_t r = 0; r < split; ++r) {
      const model::FamilyCard::Memory b = m.copy().share(r).memory();
      const size_t at = c * split + r;
      const mqb::serve::VramCard chart = cli::serve::card_chart(
          {.weights = b.weights, .kv = b.kv, .state = b.state, .scratch = b.scratch, .drafter = mqb::serve::of_card(beside, r),
           .tower = at < files.bytes().size() ? files.bytes()[at] : 0, .reserve = s.reserve,
           .total = cards.of[c][r]->memory_bytes()});
      std::print(stderr, "{}", mqb::serve::vram_block(chart, uint32_t(at), copies * split, mqb::serve::vram_utf8()));
      in_host += b.host, later += b.later;
    }
    if (in_host != 0) std::print(stderr, "{}\n", cli::serve::host_line(in_host, host_free));
    st.requests += a.requests;
    st.pools.push_back({.requests = a.requests, .pages = pages.now, .ceiling = pages.ceiling,
                        .step = family->pool_growth(a, split).step, .one_request = m.max_len(),
                        .asked = s.max_len.is_auto ? info.trained_context : s.max_len.value});
    if (info.writes) std::print(stderr, "{}\n", cli::serve::pool_line(st, c, cards.tag(c)));
  }
  Places places(each);
  struct TowersHeld {   // a tower's memory is its card's context's: it goes before the cards do
    server::Options& options;
    ~TowersHeld() { options.media.reset(); }
  } const held{options};
  if (ask.media) {
    std::vector<l0::Context*> on;
    for (const auto& card : cards.all) on.push_back(card.get());
    options.media = files.open(on);
  }
  options.routes = routes.get();
  options.route_width = checkpoint.facts().hidden;
  // sized once the model and the tower are loaded: "available" then excludes the process's own load
  std::unique_ptr<PinnedAlloc> prefix;
  if (info.writes) prefix = cli::serve::prefix_cache(*cards.all[0], s.prefix_auto, s.prefix_cache_gb, later, options);
  if (info.writes)
    for (const auto& m : served) m->settle_memory();

  // ---- the lines, and the server
  const prefill::Facts& prompt = served[0]->copy().prompt().facts();
  st.prefill = int8_pass ? "l0-int8" : "l0";
  st.chunk = prompt.most_rows;
  st.kv = ask.kv == model::KvForm::Int8 ? "int8" : "bf16";
  st.deterministic = f.deterministic;
  st.vision = options.media && options.media->takes(media_tower::Kind::Image);
  st.spec = drafter.spec();
  st.spec_k = drafter.most;
  if (drafter.kind) st.drafter = std::string(drafter.kind->name()) + (drafter.path.empty() ? "" : ", " + drafter.path);
  if (info.writes) {
    const cli::drafter_origin::Origin origin =
        drafter.path.empty() ? cli::drafter_origin::Origin{} : cli::drafter_origin::read(drafter.path);
    for (const std::string& line : cli::serve::drafter_lines(*info.settings, f.spec, st.spec,
                                                             drafter.kind ? drafter.kind->name() : "", drafter.most,
                                                             drafter.why, origin))
      std::print(stderr, "{}\n", line);
  }
  std::print(stderr, "{}\n", cli::serve::chunk_line(f.prefill_chunk.given && f.prefill_chunk.value != "auto",
                                                   plans[0].ask.chunk_rows, st.chunk));
  if (served[0]->trees_missing()) std::print(stderr, "{}\n", cli::serve::kTreesMissing);
  if (own_text)
    std::print(stderr, "spec: a request's own earlier text drafts too, up to {:d} ids a round\n", served[0]->step_rows() - 1);
  options.parallel_desc = cli::serve::mode_text(st);
  const auto spec_text = [own_text, name = std::string(drafter.kind ? drafter.kind->name() : "")](uint32_t most) {
    std::string text = most == 0 ? "" : std::format("{}, up to {:d} drafts, each round's count planned", name, most);
    if (own_text) text += (text.empty() ? "" : "; ") + std::string("copies of a request's own text");
    return text.empty() ? std::string("off") : text;
  };
  options.spec = spec_text(drafter.most);
  options.copies = own_text;
  // what a reconfigure switches in place: the drafting, off or at up to its drafts
  cli::InPlace in{.spec = st.spec == "off" && own_text ? "copies" : st.spec, .spec_auto = f.spec == "auto",
                  .spec_max = st.spec_k};
  in.set = [&, drafters](uint32_t k, bool on, server::Options& opts) {
    std::vector<MqbServed::Drafter> now = on ? drafters : std::vector<MqbServed::Drafter>{};
    for (MqbServed::Drafter& d : now) d.most = k;
    for (auto& m : served) m->draft_with(now, on && own_text);
    opts.spec = on ? spec_text(now.empty() ? 0 : k) : "off";
    opts.copies = on && own_text;
  };
  options.reconfigure = cli::reconfigure<cli::serve::Flags>(std::move(in));
  options.started = cli::serve::started_json(st);
  server::Server server({tokenizer, *chat_template}, options, places);
  std::print(stderr, "b70-serve: {} on http://{}:{:d}, {}\n", options.served_model, options.host, options.port,
             cli::serve::listening_line(st));
  return listen_until_stopped(server, options);
}

}  // namespace mqb::serve
