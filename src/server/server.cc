#include "server/server.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <print>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "server/anthropic.h"
#include "server/api_key.h"
#include "server/batch_engine.h"
#include "server/chat_qwen4.h"
#include "server/json_struct.h"
#include "server/loop_guard.h"
#include "server/lookup_in_dflash.h"
#include "server/metrics.h"
#include "server/prompt_lookup.h"
#include "server/reasoning_memory.h"
#include "server/scheduler.h"
#include "server/sha256.h"
#include "server/step_k.h"
#include "server/structured_output.h"
#include "server/thinking_sign.h"
#include "server/trace.h"

namespace server {
namespace {

uint64_t unix_time() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count());
}

double steady_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The disk tier's settings while the prefix cache is on and a directory was named; null otherwise.
const DiskConfig* disk_of(const Options& o) {
  return o.prefix_disk.dir.empty() || o.prefix_cache_bytes == 0 ? nullptr : &o.prefix_disk;
}

// The prefix cache `make` builds over `disk`. After a reset or reconfigure (`fall_back`) a disk tier that cannot start
// again (its directory removed or made unwritable meanwhile) leaves the cache in RAM alone rather than the server with
// none; `off` gets why, for the log and the route's answer. At startup the error stands, as b70-serve's refusal.
template <class Make>
auto over_disk(const DiskConfig* disk, bool fall_back, std::string& off, const Make& make) {
  off.clear();
  if (!fall_back || disk == nullptr) return make(disk);
  try {
    return make(disk);
  } catch (const std::exception& error) {
    off = std::format("the disk tier did not start again ({}); the prefix cache keeps to RAM until the next reset or "
                      "reconfigure", error.what());
  }
  std::print(stderr, "b70-serve: {}\n", off);
  return make(nullptr);
}

std::string request_id(bool chat, uint64_t sequence) {
  return std::string(chat ? "chatcmpl-" : "cmpl-") + std::to_string(sequence);
}

// a 503: the queue is full, every image place is taken (ImagePlace), or an image's host memory cannot be allocated now.
struct Busy : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// the queue is full (with --max-queued-requests a 429)
struct QueueFull : Busy {
  using Busy::Busy;
};

// --request-timeout: when the request's time is up (steady seconds; 0: never). Asked with its cancel signal: a request
// cancelled once it has passed, while the server is not stopping, ends with finish_reason "timeout".
struct Deadline {
  double at = 0;
  bool passed() const { return at != 0 && steady_seconds() >= at; }
};

// The request was cancelled (its client hung up, or the server is stopping) before its prefill (the serial server's
// queue): nothing ran, nobody reads the reply.
struct ClientGone : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The 400 of a request's image `k` (from 0) of `n` that the vision side refused: what is wrong with it (VisionIface's
// std::invalid_argument).
BadRequest image_refusal(size_t k, size_t n, const std::string& why) {
  return BadRequest("image " + std::to_string(k + 1) + " of " + std::to_string(n) + ": " + why);
}
// The 503 of an image whose host memory cannot be allocated now (std::bad_alloc): the server's state, not the image's
// fault - its peak was charged from its header within the size limits.
Busy no_image_memory(size_t k, size_t n) {
  return Busy("image " + std::to_string(k + 1) + " of " + std::to_string(n) +
              ": the host memory it needs cannot be allocated now: retry later");
}

// A request the engine failed: the reply's error body, and the same reason on the server's log (the client may not
// print the body; the log would otherwise show nothing for it).
std::string server_error(const std::exception& error) {
  std::print(stderr, "request: failed: {}\n", error.what());
  std::fflush(stderr);
  return error_body(error.what(), "server_error");
}

// How often a request waiting for its deltas under the scheduler asks whether its client is still there (a hang-up
// during a long prefill writes nothing that could fail).
constexpr auto kClientPoll = std::chrono::milliseconds(200);

// Every route b70-serve answers - the Server's and, while the model loads, the LoadingListener's.
constexpr const char* kChatRoute = "/v1/chat/completions";
constexpr const char* kMessagesRoute = "/v1/messages";   // the Anthropic Messages API (server/anthropic.h)
constexpr const char* kCountTokensRoute = "/v1/messages/count_tokens";
constexpr const char* kCompletionsRoute = "/v1/completions";
constexpr const char* kModelsRoute = "/v1/models";
constexpr const char* kModelRoute = R"(/v1/models/(.+))";   // one model by id (ids may hold a slash)
constexpr const char* kTokenizeRoute = "/tokenize";
constexpr const char* kDetokenizeRoute = "/detokenize";
constexpr const char* kHealthRoute = "/health";   // liveness: 200 once the model is loaded, whatever the queue holds
constexpr const char* kReadyRoute = "/ready";     // readiness: 200 while the queue takes another request
constexpr const char* kVersionRoute = "/version";
constexpr const char* kReconfigureRoute = "/v1/control/reconfigure";
constexpr const char* kResetRoute = "/v1/control/reset";
constexpr const char* kMetricsRoute = "/metrics";   // --metrics only
constexpr const char* kStatusRoute = "/v1/status";

// GET /version: the project's version (CMake's project(VERSION)), the same before and after the load.
void version_route(httplib::Server& svr) {
  svr.Get(kVersionRoute, [](const httplib::Request&, httplib::Response& response) {
    response.set_content(nlohmann::json{{"version", B70_VERSION}}.dump(), "application/json");
  });
}

// --prefill-chunk `rows` on a server of several requests over `b`: why it is refused, empty when it is not. The engine's
// planned width is its pass (pass_rows) or else the cut of a long prompt's first chunk (every engine's chunk cap); the
// width is a multiple of the pass's share (kPassRowAlign) up to it.
std::string prefill_chunk_refusal(uint32_t rows, BatchEngineIface& b) {
  uint32_t planned = b.pass_rows();
  if (planned == 0)
    for (uint32_t s = 0; s < b.slots(); ++s) planned = std::max(planned, b.prefill_cut(s, 0, 1u << 30));
  if (rows % kPassRowAlign != 0 || (planned != 0 && rows > planned))
    return "--prefill-chunk " + std::to_string(rows) + ": a multiple of " + std::to_string(kPassRowAlign) +
           (planned != 0 ? " up to the " + std::to_string(planned) + " rows the engine planned" : std::string());
  return {};
}

}  // namespace

struct LoadingListener::Impl {
  httplib::Server svr;
  std::thread thread;
  std::string host;
  int port = 0;
};

LoadingListener::LoadingListener(const Options& opts) : impl_(std::make_unique<Impl>()) {
  impl_->host = opts.host;
  impl_->port = opts.port;
  const auto loading = [](const httplib::Request&, httplib::Response& response) {
    response.status = 503;
    response.set_content(error_body("the model is still loading; GET /health answers 200 once it is ready",
                                    "server_error"),
                         "application/json");
  };
  impl_->svr.Post(kChatRoute, loading);
  impl_->svr.Post(kCompletionsRoute, loading);
  const auto messages_loading = [](const httplib::Request&, httplib::Response& response) {
    response.status = messages_status(503);
    response.set_content(messages_error_body(503, "the model is still loading; GET /health answers 200 once it is ready"),
                         "application/json");
  };
  impl_->svr.Post(kMessagesRoute, messages_loading);
  impl_->svr.Post(kCountTokensRoute, messages_loading);
  impl_->svr.Post(kTokenizeRoute, loading);
  impl_->svr.Post(kDetokenizeRoute, loading);
  impl_->svr.Post(kReconfigureRoute, loading);
  impl_->svr.Post(kResetRoute, loading);
  impl_->svr.Get(kModelsRoute, loading);
  impl_->svr.Get(kModelRoute, loading);
  impl_->svr.Get(kStatusRoute, loading);
  for (const char* route : {kHealthRoute, kReadyRoute})
    impl_->svr.Get(route, [](const httplib::Request&, httplib::Response& response) {
      response.status = 503;
      response.set_content(R"({"status":"loading"})", "application/json");
    });
  version_route(impl_->svr);
  require_api_key(impl_->svr, opts.api_key);
}

LoadingListener::~LoadingListener() { stop(); }

bool LoadingListener::start() {
  if (!impl_->svr.bind_to_port(impl_->host, impl_->port)) return false;
  impl_->thread = std::thread([this] { (void)impl_->svr.listen_after_bind(); });
  return true;
}

void LoadingListener::stop() {
  impl_->svr.stop();
  if (impl_->thread.joinable()) impl_->thread.join();
}

struct Server::Impl {
  httplib::Server svr;
  std::set<uint32_t> eos;
  mutable std::mutex state_mutex;
  std::condition_variable queue_changed;
  std::mutex store_mutex;   // held by a streamed request's request-end store, after its release()
  uint64_t next_ticket = 0;
  uint64_t serving = 0;
  size_t waiting = 0;
  std::set<uint64_t> left;   // the tickets whose requests left the queue (--request-timeout): release() skips them
  size_t imaging = 0;   // the requests reading their images (ImagePlace)
  int port = 0;
  std::thread thread;
  std::atomic<uint64_t> next_id{0};
  uint64_t id_seed = std::random_device{}() * 0x100000000ull + std::random_device{}();   // the Messages API's msg_ ids
  std::atomic<uint64_t> next_log{0};
  uint64_t created = unix_time();
  std::unique_ptr<PrefixSession> prefix;
  bool media = false;   // the serial engine holds the last request's images (EngineIface::set_media)
  // the request's ids (and, with lookup_history, earlier requests' generated ids).
  PromptLookup lookup;
  std::deque<std::vector<uint32_t>> lookup_history;
  // prompt lookup inside DFlash's policy (its state is per request, its counters the server's).
  std::optional<LookupInDFlash> lookup_in_dflash;
  // the scheduler path (an engine of more than one slot).
  BatchEngineIface* batch = nullptr;
  std::mutex prompt_mutex;   // render + encode, one request at a time (as the serial server's queue made them)
  std::unique_ptr<PrefixSlots> slot_cache;
  std::unique_ptr<Scheduler> sched;
  // The control routes' turn on a server of several requests (state_mutex, queue_changed): the requests submitted and
  // not yet gone (each BatchedRun's), and a turn held - a request arriving then waits before its submit.
  size_t runs = 0;
  bool turn = false;
  // The prefix cache's size at startup: what its pinned host memory holds, the most a reconfigure may ask.
  size_t prefix_bytes_started = 0;
  size_t disk_cap_started = 0;   // the disk tier's cap at startup (0: started without one)
  std::string disk_off;          // why the last reset or reconfigure left the disk tier off ("": it was not)
  // `--mtp auto` chooses each iteration's drafts (server::StepK) for greedy requests on an engine that
  // reports the head's probabilities - one calibration for the server (the head's, not a request's).
  bool step_k = false;
  DraftCalib draft_calib;
  // GuardTags::close_text tokenised (under prompt_mutex, on first use).
  std::string guard_close_text;
  std::vector<uint32_t> guard_close;
  // The tool-call block's open and close marker ids (GuardSection::Call), tokenised once (under prompt_mutex) on the
  // first request with an exempt server-side penalty; nullopt: either marker is not one id.
  bool call_marks_read = false;
  std::optional<std::pair<uint32_t, uint32_t>> call_marks;
  // Structured output (under prompt_mutex): every id's bytes and markers, read once, and the output grammars by their
  // spec (server/structured_output.h output_grammar_key), at most kGrammars of them kept.
  std::shared_ptr<const grammar::TokenTable> tokens;
  std::map<std::string, std::shared_ptr<const grammar::Grammar>> grammars;
  static constexpr size_t kGrammars = 64;
  // Multi-turn coding-agent reasoning and raw tool-call JSON memory (thread-safe bounded LRU).
  ReasoningMemory reasoning_memory;
  // stop() sets it first: every request's cancel signal (beside its own client's hang-up) from then on.
  std::atomic<bool> stopping{false};
  std::unique_ptr<Metrics> metrics;   // --metrics (null: off)
  std::unique_ptr<Tracer> tracer;     // --metrics --otlp-traces-endpoint (null: off)
  std::string fingerprint;            // system_fingerprint(opts_.fingerprint_setup); empty: none
  // The Messages API's thinking signatures (Options::thinking_dir) and the model they are bound to: the export's digest
  // from the fingerprint's setup (a reconfigure leaves it), else the served name.
  std::unique_ptr<ThinkingSigner> signer;
  std::string model_fingerprint;
  // The setup as started, and each reconfigured key's value as the first change named it (its `from`).
  std::map<std::string, std::string> started_setup, started_from;
};

Server::Server(Deps deps, Options opts, BatchEngineIface* batch)
    : deps_(deps), opts_(std::move(opts)), impl_(std::make_unique<Impl>()) {
  if (const std::string why = otlp_refusal(opts_.metrics, opts_.otlp_traces_endpoint); !why.empty())
    throw std::invalid_argument(why);
  impl_->eos.insert(opts_.eos_ids.begin(), opts_.eos_ids.end());
  if (batch != nullptr && batch->slots() > 1) {
    impl_->batch = batch;
    if (opts_.spec_dflash_lookup && batch->dflash_window() == 0)   // replica's one request a card has it
      throw std::invalid_argument("prompt lookup inside the drafter needs the drafter on every card's engine");
    if (opts_.spec_mtp_lookup && !batch->mtp_lookup())   // replica's one request a card has it
      throw std::invalid_argument("prompt lookup inside MTP needs the MTP head on every card's engine");
  }
  configure_spec();
  if (opts_.recompute_answers) opts_.parallel_desc += ", deterministic";
  if (!opts_.fingerprint_setup.empty()) {
    opts_.fingerprint_setup["parallel-desc"] = opts_.parallel_desc;
    impl_->started_setup = opts_.fingerprint_setup;
    impl_->fingerprint = system_fingerprint(opts_.fingerprint_setup);
  }
  impl_->signer = std::make_unique<ThinkingSigner>(opts_.thinking_dir, ThinkingSigner::kCapBytes, opts_.thinking_key_file);
  if (!impl_->signer->warning().empty()) std::print(stderr, "warning: {}\n", impl_->signer->warning());
  impl_->model_fingerprint =
      opts_.fingerprint_setup.contains("export") ? opts_.fingerprint_setup.at("export") : opts_.served_model;
  if (opts_.sampling_defaults)
    std::print(stderr, "{}\n",
               loop_default_line(opts_.chat_format, opts_.override_presence, opts_.sampling_defaults->presence_penalty));
  if (opts_.session_lookup) {
    const auto& lookup = *opts_.session_lookup;
    const auto& recorder = opts_.session_recorder;
    const std::string target = recorder
        ? std::format("recording to {} ({:d} sessions, {:.1f} MB)", recorder->dir(), recorder->sessions(),
                      recorder->recording_bytes() / 1e6)
        : lookup.dir();
    std::print(stderr, "session lookup: {}; {}{}\n", target, lookup.description(),
               opts_.spec_mtp_lookup || opts_.spec_dflash_lookup ? "" :
               "; the current configuration has no lookup drafter");
    opts_.session_lookup->start();
  }
  // under the scheduler the cache is per slot (PrefixSlots) and deps_.engine is never hooked or driven.
  impl_->prefix = std::make_unique<PrefixSession>(deps_.engine, impl_->batch ? 0 : opts_.prefix_cache_bytes,
                                                  opts_.prefix_alloc, disk_of(opts_), opts_.recompute_answers);
  impl_->prefix_bytes_started = opts_.prefix_cache_bytes;
  if (disk_of(opts_)) impl_->disk_cap_started = opts_.prefix_disk.cap_bytes;
  if (opts_.prefill_chunk != 0 && impl_->batch) {   // one request at a time: the engine's plan took the width
    const std::string why = prefill_chunk_refusal(opts_.prefill_chunk, *impl_->batch);
    if (!why.empty()) throw std::invalid_argument(why);
  }
  if (impl_->batch) start_scheduler(false);
  impl_->svr.set_tcp_nodelay(opts_.tcp_nodelay);
  require_api_key(impl_->svr, opts_.api_key);
  // With images a request body holds them as base64: 64 screenshots of 1,920 x 1,080 as PNG are up to 8.3 MB each
  // (6.2 MB of pixels that do not compress), 530 MB together - past httplib's 100 MB.
  if (opts_.vision) impl_->svr.set_payload_max_length(size_t(640) << 20);
  impl_->svr.Post(kChatRoute,
                  [this](const httplib::Request& request, httplib::Response& response) {
                    handle(request, response, Route::Chat);
                  });
  impl_->svr.Post(kCompletionsRoute,
                  [this](const httplib::Request& request, httplib::Response& response) {
                    handle(request, response, Route::Completions);
                  });
  impl_->svr.Post(kMessagesRoute,
                  [this](const httplib::Request& request, httplib::Response& response) {
                    handle(request, response, Route::Messages);
                  });
  impl_->svr.Post(kCountTokensRoute, [this](const httplib::Request& request, httplib::Response& response) {
    count_tokens(request, response);
  });
  impl_->svr.Get(kModelsRoute, [this](const httplib::Request&, httplib::Response& response) {
    const uint32_t max_len = impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len();
    response.set_content(models_body(opts_.served_model, impl_->created, max_len), "application/json");
  });
  impl_->svr.Get(kModelRoute, [this](const httplib::Request& request, httplib::Response& response) {
    if (request.matches[1] != opts_.served_model) {
      response.status = 404;
      response.set_content(error_body("The model '" + std::string(request.matches[1]) + "' does not exist",
                                      "invalid_request_error"),
                           "application/json");
      return;
    }
    const uint32_t max_len = impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len();
    response.set_content(model_body(opts_.served_model, impl_->created, max_len), "application/json");
  });
  impl_->svr.Post(kTokenizeRoute, [this](const httplib::Request& request, httplib::Response& response) {
    you_make_me_wanna_meow(request, response);   // /tokenize
  });
  impl_->svr.Post(kDetokenizeRoute, [this](const httplib::Request& request, httplib::Response& response) {
    you_make_me_wanna_hiss(request, response);   // /detokenize
  });
  // The Server exists only once the model is loaded: it is live (the LoadingListener answers 503 before it).
  impl_->svr.Get(kHealthRoute, [this](const httplib::Request&, httplib::Response& response) {
    response.set_content(nlohmann::json{{"status", "ok"}, {"model", opts_.served_model}}.dump(), "application/json");
  });
  // Ready while a request arriving now would be taken: 503 {"status":"full"} while the queue would refuse it, so a load
  // balancer sends the next request to another server.
  impl_->svr.Get(kReadyRoute, [this](const httplib::Request&, httplib::Response& response) {
    size_t waiting = 0;
    bool full = false;
    {
      std::lock_guard<std::mutex> lock(impl_->state_mutex);
      if (impl_->batch) {
        if (!impl_->turn) {   // a control route's turn may be swapping the scheduler; requests wait for it, none refused
          waiting = impl_->sched->waiting();
          full = impl_->sched->full();
        }
      } else {   // as acquire()
        waiting = impl_->waiting;
        full = impl_->next_ticket != impl_->serving && impl_->waiting >= opts_.queue_depth;
      }
    }
    if (full) response.status = 503;
    response.set_content(nlohmann::json{{"status", full ? "full" : "ready"}, {"waiting", waiting}}.dump(),
                         "application/json");
  });
  impl_->svr.Post(kReconfigureRoute, [this](const httplib::Request& request, httplib::Response& response) {
    reconfigure(request, response);
  });
  impl_->svr.Post(kResetRoute, [this](const httplib::Request& request, httplib::Response& response) {
    reset_to_load(request, response);
  });
  version_route(impl_->svr);
  // GET /v1/status: the requests running and waiting, and the KV page pools as of the scheduler's last tick - their
  // pages now, those free, those borrowed from the expert cache and the most they may grow to (all 0 without a pool)
  impl_->svr.Get(kStatusRoute, [this](const httplib::Request&, httplib::Response& response) {
    nlohmann::json j{{"running", 0}, {"waiting", 0}};
    PoolStatus pool;
    {
      std::lock_guard<std::mutex> lock(impl_->state_mutex);
      if (impl_->batch) {
        if (!impl_->turn) {   // a control route's turn may be swapping the scheduler
          j["running"] = impl_->sched->active();
          j["waiting"] = impl_->sched->waiting();
          pool = impl_->sched->pool_status();
        }
      } else {
        j["running"] = impl_->next_ticket != impl_->serving ? 1 : 0;
        j["waiting"] = impl_->waiting;
      }
    }
    j["kv_pool"] = {{"pages", pool.pages}, {"free", pool.free}, {"borrowed", pool.borrowed},
                    {"ceiling", pool.ceiling}, {"page_positions", pool.page_positions}};
    response.set_content(j.dump(), "application/json");
  });
  if (opts_.metrics) {
    impl_->metrics = std::make_unique<Metrics>(opts_.served_model,
                                               impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len(),
                                               opts_.parallel_desc);
    if (!opts_.otlp_traces_endpoint.empty())
      impl_->tracer = std::make_unique<Tracer>(opts_.otlp_traces_endpoint, opts_.otlp_queue_spans);
    impl_->svr.Get(kMetricsRoute, [this](const httplib::Request&, httplib::Response& response) {
      Metrics::State state;
      {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        if (impl_->batch) {
          // a control route's turn may be swapping the scheduler: no request runs then
          if (!impl_->turn) {
            state.running = double(impl_->sched->active());
            state.waiting = double(impl_->sched->waiting());
            state.kv_usage = impl_->sched->kv_usage();
          }
        } else {   // the serial server: the ticket being served, the ones queued behind it
          state.running = impl_->next_ticket != impl_->serving ? 1 : 0;
          state.waiting = double(impl_->waiting);
          state.kv_usage = impl_->metrics->kv_usage();
        }
      }
      std::optional<uint64_t> dropped;
      if (impl_->tracer) dropped = impl_->tracer->dropped();
      response.set_content(impl_->metrics->text(state, dropped), "text/plain; version=0.0.4; charset=utf-8");
    });
  }
}

void Server::configure_spec() {
  if (opts_.spec_lookup) {
    if (deps_.engine.verify_k() == 0)
      throw std::invalid_argument("external prompt-lookup drafts: this engine cannot verify them");
    if (deps_.engine.mtp_k() != 0)
      throw std::invalid_argument("external prompt-lookup drafts and the MTP head are one proposer each; pick one");
    if (opts_.lookup_min_match < PromptLookup::kMinMatch ||
        opts_.lookup_min_match > impl_->lookup.options().max_match)
      throw std::invalid_argument("the lookup minimum match must be in [2, 64]");
  }
  if (opts_.spec_dflash_lookup) {
    if (opts_.spec_lookup)
      throw std::invalid_argument("prompt lookup inside DFlash and external prompt-lookup drafts are one proposer each; pick one");
    if (deps_.engine.mtp_k() == 0 || deps_.engine.dflash_window() == 0)
      throw std::invalid_argument("prompt lookup inside DFlash: this engine has no DFlash drafter to fall back to");
    LookupInDFlashOptions o;
    o.window = deps_.engine.dflash_window();
    o.max_k = deps_.engine.mtp_k();
    o.in_window_cascade = true;
    impl_->lookup_in_dflash.emplace(o);
  }
  if (!opts_.spec_dflash_lookup && !opts_.spec_mtp_lookup) impl_->lookup_in_dflash.reset();
  if (opts_.spec_mtp_lookup) {   // the same policy, no window
    if (opts_.spec_lookup || opts_.spec_dflash_lookup)
      throw std::invalid_argument("prompt lookup inside MTP and the other prompt-lookup modes are one proposer each");
    if (!deps_.engine.mtp_lookup())
      throw std::invalid_argument("prompt lookup inside MTP: this engine has no MTP head to fall back to");
    LookupInDFlashOptions o;
    o.window = 0;
    o.max_k = deps_.engine.mtp_k();
    o.wide_k = deps_.engine.lookup_wide_k();   // long runs in the engine's wide verify list
    o.deep_k = deps_.engine.lookup_deep_k();   // and in its 32- and 64-row lists
    deps_.engine.lookup_policy(o);
    impl_->lookup_in_dflash.emplace(o);
  }
  {
    // under replica: the scheduler's greedy rows choose their drafts per step beside lookup inside MTP,
    // as the serial server's do.
    const bool chooses = impl_->batch ? impl_->batch->chooses_drafts() : deps_.engine.chooses_drafts();
    impl_->step_k = opts_.mtp_auto && chooses;
  }
}

void Server::start_scheduler(bool restart) {
  BatchEngineIface& b = *impl_->batch;
  SchedulerOptions so;
  so.queue_depth = opts_.queue_depth;
  so.eos_ids = opts_.eos_ids;
  so.prefill_rows = opts_.prefill_chunk;
  so.reuse_prompt_kv = opts_.reuse_prompt_kv;
  if (b.spec_k() > 0) {   // --spec mtp (or DFlash): the serial loop's K rule, per request
    so.spec = opts_.mtp_adaptive;
    so.spec_fixed_k = opts_.mtp_auto ? 0 : b.spec_k();
  }
  so.lookup = opts_.spec_lookup;
  so.lookup_min_match = opts_.lookup_min_match;
  so.lookup_history = opts_.lookup_history;
  so.lookup_adaptive = opts_.lookup_adaptive;
  so.mtp_lookup = opts_.spec_mtp_lookup;   // per request on its card
  so.dflash_lookup_window = opts_.spec_dflash_lookup ? b.dflash_window() : 0;   // the same in a drafter
  so.step_k = impl_->step_k;
  so.kv_usage = opts_.metrics;
  so.pool_status = true;   // GET /v1/status
  so.media_held = restart && opts_.vision != nullptr;
  if (opts_.prefix_cache_bytes != 0) {
    if (opts_.prefix_alloc == nullptr) throw std::invalid_argument("Server: a prefix cache budget needs an allocator");
    impl_->slot_cache = over_disk(disk_of(opts_), restart, impl_->disk_off, [&](const DiskConfig* disk) {
      return std::make_unique<PrefixSlots>(b, opts_.prefix_cache_bytes, *opts_.prefix_alloc, disk,
                                           opts_.recompute_answers);
    });
  }
  impl_->sched = std::make_unique<Scheduler>(b, so, impl_->slot_cache.get());
  impl_->sched->start();
}

// After a control route, the turn held: the engine as loaded, the speculative state and the scheduler over opts_.
void Server::restart_scheduler() {
  impl_->sched->stop();
  impl_->sched.reset();
  impl_->slot_cache.reset();   // its entries back to the pinned host memory
  impl_->batch->set_hooked(opts_.prefix_cache_bytes != 0);
  impl_->batch->reset_to_load();
  configure_spec();   // over the engine's settings as they now are
  start_scheduler(true);
}

bool Server::batch_turn(bool if_idle) {
  std::unique_lock<std::mutex> lock(impl_->state_mutex);
  if (if_idle && (impl_->turn || impl_->runs != 0)) return false;
  impl_->queue_changed.wait(lock, [this] { return !impl_->turn; });
  impl_->turn = true;
  impl_->queue_changed.wait(lock, [this] { return impl_->runs == 0; });
  return true;
}

void Server::end_turn() {
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->turn = false;
  }
  impl_->queue_changed.notify_all();
}

Server::~Server() {
  stop();
  if (impl_ && impl_->sched) impl_->sched->stop();
}

bool Server::bind() {
  int bound = 0;
  if (opts_.port == 0) {
    bound = impl_->svr.bind_to_any_port(opts_.host);
    if (bound <= 0) return false;
  } else {
    if (!impl_->svr.bind_to_port(opts_.host, opts_.port)) return false;
    bound = opts_.port;
  }
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  impl_->port = bound;
  return true;
}

bool Server::listen() {
  if (!bind()) return false;
  if (stopping()) return true;   // stop() came before the port was bound: it had nothing to close
  // One line when the server is up: where, which model, how it uses the cards, the speculative decoding the engine
  // resolved (not the flags asked), the context each card holds, the prefix cache.
  {
    EngineIface& e = deps_.engine;
    std::string spec = "off";
    if (opts_.spec_lookup) {
      spec = "prompt lookup, K <= " + std::to_string(e.verify_k()) + " adaptive per request";
    } else if (e.mtp_k() > 0) {
      const bool confidence = opts_.chat_format.kind == ChatFormat::Kind::Mistral5 && !opts_.mtp_adaptive.fixed;
      const char* policy = confidence || (opts_.mtp_auto && impl_->step_k) ? " adaptive per step"
                           : opts_.mtp_auto ? " adaptive per request" : " fixed";
      spec = std::string(e.drafter_key() != 0 ? "dflash" : "mtp") + ", K <= " + std::to_string(e.mtp_k()) +
             policy +
             (opts_.spec_dflash_lookup ? ", lookup inside dflash" : "") +
             (opts_.spec_mtp_lookup ? ", lookup inside mtp" : "");
    }
    std::string ctx;
    if (impl_->batch) {
      for (uint32_t s = 0; s < impl_->batch->slots(); ++s)
        ctx += (s ? " / " : "") + std::to_string(impl_->batch->slot_max_len(s));
      // One slot per card names the cards; several slots on a card (replica x slots) per slot.
      ctx += impl_->batch->overlaps_prefill() && impl_->batch->slots() == 2 ? " ids (card 0 / card 1)" : " ids per slot";
    } else {
      ctx = std::to_string(e.max_len()) + " ids";
    }
    std::string prefix = impl_->batch ? "per card, one host store" : "off";
    if (opts_.prefix_cache_bytes) prefix = std::to_string(opts_.prefix_cache_bytes >> 30) + " GiB of system RAM";
    else if (opts_.reuse_prompt_kv) prefix = "on the card, in each slot's KV";
    if (disk_of(opts_))
      prefix += std::format(" + {:.0f} GB on disk ({})", opts_.prefix_disk.cap_bytes / 1e9, opts_.prefix_disk.dir);
    std::print(stderr, "b70-serve: ready on http://{}:{:d} - model {}{}{}; speculative decoding {}; context {};"
                       " prefix cache {}\n",
               opts_.host.c_str(), impl_->port, opts_.served_model.c_str(),
               opts_.parallel_desc.empty() ? "" : "; parallel ", opts_.parallel_desc.c_str(), spec.c_str(),
               ctx.c_str(), prefix.c_str());
    if (impl_->metrics)
      std::print(stderr, "metrics: http://{}:{:d}{} (vLLM metric names; vLLM's Grafana dashboard works as is: {})\n",
                 opts_.host, impl_->port, kMetricsRoute, kVllmDashboard);
    if (impl_->tracer)
      std::print(stderr, "traces: OTLP/HTTP JSON to {} - one trace a request, a traceparent header its parent\n",
                 impl_->tracer->url());
    std::fflush(stderr);
  }
  return impl_->svr.listen_after_bind();
}

bool Server::start() {
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    if (impl_->thread.joinable() || impl_->port != 0) return false;
  }
  if (!bind()) return false;
  impl_->thread = std::thread([this] { (void)impl_->svr.listen_after_bind(); });
  return true;
}

void Server::stop() {
  if (!impl_) return;
  // Every request stops at its next decode step or prompt chunk (stopping() is part of each one's cancel signal), so
  // the listener's join below waits for that, not for the requests' last ids.
  impl_->stopping = true;
  {
    // a control route's turn may be swapping the scheduler (with no request running): its requests are then cancelled
    // by their own HTTP threads, which poll stopping()
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    if (impl_->sched && !impl_->turn) impl_->sched->cancel_all();
  }
  impl_->svr.stop();
  if (impl_->thread.joinable()) impl_->thread.join();
}

bool Server::stopping() const { return impl_->stopping.load(std::memory_order_relaxed); }

int Server::bound_port() const {
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  return impl_->port;
}

Server::Turn Server::acquire(uint64_t& ticket, bool queue, double until) {
  std::unique_lock<std::mutex> lock(impl_->state_mutex);
  const bool busy = impl_->next_ticket != impl_->serving;
  if (queue && busy && impl_->waiting >= opts_.queue_depth) {
    ticket = static_cast<uint64_t>(impl_->waiting);
    return Turn::Full;
  }
  ticket = impl_->next_ticket++;
  if (ticket == impl_->serving) return Turn::Taken;
  ++impl_->waiting;
  const auto turn = [this, ticket] { return ticket == impl_->serving; };
  bool taken = true;
  if (until == 0) {
    impl_->queue_changed.wait(lock, turn);
  } else {
    const auto at = std::chrono::steady_clock::time_point(
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(until)));
    taken = impl_->queue_changed.wait_until(lock, at, turn);
    if (!taken) impl_->left.insert(ticket);
  }
  --impl_->waiting;
  return taken ? Turn::Taken : Turn::Late;
}

void Server::wait_stored() { std::lock_guard<std::mutex> stored(impl_->store_mutex); }

void Server::drop_media() {
  if (!impl_->media) return;
  deps_.engine.set_media(nullptr);
  impl_->media = false;
}

void Server::release() {
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    ++impl_->serving;
    while (impl_->left.erase(impl_->serving) != 0) ++impl_->serving;
  }
  impl_->queue_changed.notify_all();
}

namespace {
// The request holds an image part (parse_request brought every one to this form).
bool has_image_parts(const Request& r) {
  return r.chat && std::ranges::any_of(r.messages, [](const nlohmann::ordered_json& m) {
    const nlohmann::ordered_json& c = m.at("content");
    return c.is_array() && std::ranges::any_of(c, [](const nlohmann::ordered_json& p) {
      return p.is_object() && p.contains("type") && p.at("type") == "image_url";
    });
  });
}
}  // namespace

// A place among the requests reading their images: as many as the queue holds requests (the slots, or the serial
// server's one, and --queue-depth more). Taken before a request's first image is decoded and given back once its
// images are encoded; a request that finds none is refused (Busy) before any image work.
struct Server::ImagePlace {
  explicit ImagePlace(Server& s) : impl(*s.impl_) {
    const size_t places = (impl.batch ? impl.batch->slots() : 1) + s.opts_.queue_depth;
    const std::lock_guard<std::mutex> lock(impl.state_mutex);
    if (impl.imaging >= places)
      throw Busy("server busy: " + std::to_string(impl.imaging) + " requests are reading their images");
    ++impl.imaging;
  }
  ImagePlace(const ImagePlace&) = delete;
  ~ImagePlace() {
    const std::lock_guard<std::mutex> lock(impl.state_mutex);
    --impl.imaging;
  }
  Impl& impl;
};

std::string Server::render_prompt(const Request& r, std::vector<PromptPiece>& pieces, std::vector<std::string>& images,
                                  size_t* prefix_piece_end, size_t* prefix_char_end) {
  std::string prompt;
  pieces.clear();
  images.clear();
  if (prefix_piece_end) *prefix_piece_end = 0;
  if (prefix_char_end) *prefix_char_end = 0;
  // only the Qwen4 format writes its pads
  const bool has_images = has_image_parts(r);
  if (has_images && !opts_.vision)
    throw BadRequest("image parts are refused: this server loads no vision tower (start b70-serve with --vision on)");
  try {
    nlohmann::ordered_json restored_msgs;
    std::map<size_t, std::vector<uint32_t>> restored_rids;
    const nlohmann::ordered_json* msgs_ptr = &r.messages;
    const std::map<size_t, std::vector<uint32_t>>* rids_ptr = &r.reasoning_ids;
    if (r.chat && impl_->reasoning_memory.entries() > 0 && r.messages.is_array() &&
        std::any_of(r.messages.begin(), r.messages.end(), [](const nlohmann::ordered_json& m) {
          return m.is_object() && m.value("role", std::string()) == "assistant";
        })) {
      restored_msgs = r.messages;
      restored_rids = r.reasoning_ids;
      if (impl_->reasoning_memory.restore(restored_msgs, restored_rids, r.tools) > 0) {
        msgs_ptr = &restored_msgs;
        rids_ptr = &restored_rids;
      }
    }
    const nlohmann::ordered_json& msgs = *msgs_ptr;
    const std::map<size_t, std::vector<uint32_t>>& rids = *rids_ptr;

    if (!r.chat) {
      prompt = r.prompt;
    } else if (opts_.chat_format.kind == ChatFormat::Kind::Qwen4) {
      // the release's encoder, in pieces: message data stays plain text (server/chat_qwen4.h)
      pieces = qwen4_prompt(msgs, r.tools, qwen4_controls(r.template_kwargs, r.reasoning_effort), &images, &rids,
                            prefix_piece_end);
      for (const PromptPiece& p : pieces) prompt += p.text;
    } else if (opts_.chat_format.template_kwargs()) {   // (Kolibri-1)
      // The top-level reasoning_effort becomes a template kwarg where the format reads one.
      const nlohmann::json kwargs =
          request_template_kwargs(opts_.chat_format, r.template_kwargs, r.reasoning_effort, r.enable_thinking);
      check_template_kwargs(opts_.chat_format, kwargs);
      // the kwargs after the reasoning_effort mapping may carry the enable_thinking the request did not; the
      // template variable is that one (otherwise the kwargs' value IS r.enable_thinking).
      const bool thinking = kwargs.is_object() && kwargs.contains("enable_thinking") && kwargs.at("enable_thinking").is_boolean()
                                ? kwargs.at("enable_thinking").get<bool>()
                                : r.enable_thinking;
      prompt = deps_.tmpl.render_with_kwargs(template_messages(opts_.chat_format, msgs), r.tools, thinking, kwargs);
      prompt += inkling_prompt_end(opts_.chat_format, kwargs, thinking);
      if (prefix_char_end && opts_.chat_format.kind == ChatFormat::Kind::Mistral5 && msgs.size() >= 2) {
        nlohmann::ordered_json prefix_msgs = nlohmann::ordered_json::array();
        for (size_t i = 0; i + 1 < msgs.size(); ++i) prefix_msgs.push_back(msgs[i]);
        const std::string pfx =
            deps_.tmpl.render_with_kwargs(template_messages(opts_.chat_format, prefix_msgs), r.tools, thinking, kwargs);
        if (!pfx.empty() && pfx.size() < prompt.size() && prompt.starts_with(pfx)) *prefix_char_end = pfx.size();
      }
    } else {
      prompt = deps_.tmpl.render(msgs, r.tools, r.enable_thinking);
    }
    if (prefix_char_end && *prefix_char_end == 0 && r.chat && pieces.empty() && msgs.size() >= 2 &&
        msgs[0].is_object() && msgs[0].value("role", std::string()) == "system") {
      constexpr std::string_view kImEnd = "<|im_end|>\n";
      const size_t pos = prompt.find(kImEnd);
      if (pos != std::string::npos && pos + kImEnd.size() < prompt.size()) *prefix_char_end = pos + kImEnd.size();
    }
    // a chat template writes one pad an image part, every message's parts in order (the Qwen family's templates;
    // Qwen4's encoder returned its own above)
    if (has_images && images.empty())
      for (const nlohmann::ordered_json& m : msgs)
        if (const nlohmann::ordered_json& c = m.at("content"); c.is_array())
          for (const nlohmann::ordered_json& p : c)
            if (p.is_object() && p.contains("type") && p.at("type") == "image_url")
              images.push_back(p.at("image_url").at("url").get<std::string>());
  } catch (const std::exception& error) {
    throw BadRequest(error.what());
  }
  return prompt;
}

std::vector<uint32_t> Server::probe_images(const std::vector<uint32_t>& ids, const std::vector<std::string>& images,
                                           uint32_t max_len, std::vector<VisionIface::Probe>& probes) {
  probes.clear();
  if (images.empty()) return ids;
  if (images.size() > opts_.image_limit)
    throw BadRequest(std::to_string(images.size()) + " images in one request; this server takes at most " +
                     std::to_string(opts_.image_limit) + " (--limit-mm-per-prompt)");
  std::vector<uint32_t> tokens;
  uint64_t len = ids.size();   // the prompt with every image's pad expanded
  uint64_t pixels = 0;
  for (size_t k = 0; k < images.size(); ++k) {
    try {
      probes.push_back(opts_.vision->probe(images[k]));
    } catch (const std::invalid_argument& error) {
      throw image_refusal(k, images.size(), error.what());
    } catch (const std::bad_alloc&) {
      throw no_image_memory(k, images.size());
    }
    tokens.push_back(probes.back().tokens);
    len += uint64_t(tokens.back()) - 1;
    pixels += probes.back().pixels;
  }
  if (pixels > VisionIface::kRequestPixels)
    throw BadRequest("the request's " + std::to_string(images.size()) + " images hold " +
                     std::to_string(pixels / 1'000'000) + " MP; one request takes at most " +
                     std::to_string(VisionIface::kRequestPixels / 1'000'000) + " MP: send fewer or smaller images");
  if (len + 1 > max_len)
    throw BadRequest("prompt is " + std::to_string(len) + " tokens with its " + std::to_string(images.size()) +
                     " images; max_model_len is " + std::to_string(max_len));
  const size_t pads = size_t(std::ranges::count(ids, opts_.vision->pad_id()));
  if (pads < images.size())   // the template left image parts out: of a role it writes no images for
    throw BadRequest("the chat template wrote " + std::to_string(pads) + " of the request's " +
                     std::to_string(images.size()) + " image parts: it writes no image in a message of some role "
                     "(an image in a system, assistant or tool message); send the images in user messages");
  try {
    return expand_pads(ids, tokens, opts_.vision->pad_id());
  } catch (const std::invalid_argument& error) {   // the text holds the image token itself
    throw BadRequest(std::string(error.what()) + ": the image token is written by image parts only");
  }
}

ImagePrompt Server::with_images(std::vector<uint32_t> ids, const std::vector<std::string>& images,
                                const std::vector<VisionIface::Probe>& probes, std::function_ref<bool()> gone,
                                Outcome::Images& times) {
  if (images.empty()) return {std::move(ids), {}, nullptr};
  times.t_start = steady_seconds();
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<VisionIface::Image> encoded;
  double decode_s = 0;
  for (size_t k = 0; k < images.size(); ++k) {
    if (decode_s > opts_.image_decode_s)
      throw image_refusal(k, images.size(),
                          std::format("the request's images before it took {:.1f} s to decode, over the limit of {:g} "
                                      "s: send fewer or smaller images", decode_s, opts_.image_decode_s));
    if (gone())
      throw ClientGone("the request was cancelled (the client hung up or the server is stopping) before its image " +
                       std::to_string(k + 1) + " of " + std::to_string(images.size()));
    try {
      encoded.push_back(opts_.vision->encode(images[k], probes[k], gone));
    } catch (const VisionIface::Cancelled&) {
      throw ClientGone("the request was cancelled (the client hung up or the server is stopping) in its image " +
                       std::to_string(k + 1) + " of " + std::to_string(images.size()));
    } catch (const std::invalid_argument& error) {
      throw image_refusal(k, images.size(), error.what());
    } catch (const std::bad_alloc&) {
      throw no_image_memory(k, images.size());
    }
    decode_s += encoded.back().decode_s;
    times.tower_s += encoded.back().tower_s;
    times.encoded += encoded.back().decode_s > 0;
  }
  times.t_end = steady_seconds();
  times.decode_s = decode_s;
  times.count = uint32_t(images.size());
  // the pads were checked against the images with their headers (probe_images)
  ImagePrompt p = opts_.chat_format.kind == ChatFormat::Kind::Inkling   // image tokens in the ordinary 1D positions
                      ? expand_inkling_images(ids, encoded, opts_.vision->pad_id(), opts_.vision->merge())
                      : expand_images(ids, encoded, opts_.vision->pad_id(), opts_.vision->merge());
  std::print(stderr, "images: {:d} ({:d} tokens) in {:.1f} ms\n", images.size(), p.ids.size() - ids.size() + images.size(),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  return p;
}

Server::Outcome Server::generate(const Request& r, const std::shared_ptr<SessionStore>& store,
                                 const std::function<void(const Delta&)>& emit,
                                 const std::function<bool()>& gone, Prepared* images) {
  Outcome outcome;
  outcome.t_generate = steady_seconds();
  const uint32_t max_len = deps_.engine.max_len();
  std::string prompt;
  ImagePrompt ip;
  uint32_t prefix_hint = 0;
  if (images != nullptr) {
    prompt = std::move(images->prompt);
    ip = std::move(images->ip);
    outcome.images = images->times;
    outcome.t_rendered = outcome.t_generate;
  } else {   // a request with no image part (prepare_images took those)
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);   // beside another request's prepare_images or /tokenize
    std::vector<PromptPiece> pieces;
    std::vector<std::string> parts;
    size_t prefix_piece_end = 0, prefix_char_end = 0;
    prompt = render_prompt(r, pieces, parts, &prefix_piece_end, &prefix_char_end);
    outcome.t_rendered = steady_seconds();
    if (!pieces.empty()) {
      if (parts.empty() && prefix_piece_end > 0 && prefix_piece_end < pieces.size()) {
        std::vector<PromptPiece> head(pieces.begin(), pieces.begin() + ptrdiff_t(prefix_piece_end));
        std::vector<PromptPiece> tail(pieces.begin() + ptrdiff_t(prefix_piece_end), pieces.end());
        ip.ids = deps_.tok.encode_pieces(head, /*reuse=*/false);
        prefix_hint = static_cast<uint32_t>(ip.ids.size());
        const std::vector<uint32_t> rest = deps_.tok.encode_pieces(tail, /*reuse=*/false);
        ip.ids.insert(ip.ids.end(), rest.begin(), rest.end());
      } else {
        ip.ids = deps_.tok.encode_pieces(pieces, /*reuse=*/true);
      }
    } else {
      ip.ids = deps_.tok.encode_prompt(prompt);
      if (parts.empty() && prefix_char_end > 0 && prefix_char_end < prompt.size()) {
        const std::vector<uint32_t> pfx = deps_.tok.encode(std::string_view(prompt).substr(0, prefix_char_end));
        if (!pfx.empty() && pfx.size() < ip.ids.size() && std::equal(pfx.begin(), pfx.end(), ip.ids.begin()))
          prefix_hint = static_cast<uint32_t>(pfx.size());
      }
    }
  }
  outcome.prompt_ids = std::move(ip.ids);
  outcome.t_encoded = steady_seconds();
  if (outcome.prompt_ids.empty()) throw BadRequest("prompt encodes to zero tokens");
  if (outcome.prompt_ids.size() + 1 > max_len) {
    throw BadRequest("prompt is " + std::to_string(outcome.prompt_ids.size()) +
                     " tokens; max_model_len is " + std::to_string(max_len));
  }
  const uint32_t budget = static_cast<uint32_t>(max_len - outcome.prompt_ids.size());
  const uint32_t max_tokens = std::min(r.max_tokens.value_or(budget), budget);
  outcome.usage.prompt_tokens = static_cast<uint32_t>(outcome.prompt_ids.size());
  if (gone())
    throw ClientGone("the request was cancelled (the client hung up or the server is stopping) before it started");

  // restart from the resident session or the deepest host snapshot, prefill
  // the tail (the block hook writes it through); with the cache off, reset() + prefill.
  PrefixSession& session = *impl_->prefix;
  wait_stored();
  outcome.t_stored = steady_seconds();
  // the engine's positions and image rows for this request - and plain positions again after a request with images
  if (ip.media || impl_->media) deps_.engine.set_media(ip.media);
  impl_->media = ip.media != nullptr;
  // The prompt-end snapshot's state and KV are stored after the first id is out (generate_tail). A cancel stops the
  // prompt pass at its next snapshot point (with the prefix cache on): the ids before it stay stored, the request ends
  // as one cancelled in decode does.
  try {
    outcome.prefix = session.begin(outcome.prompt_ids, r.chat && opts_.prefix_split_last, /*defer_prompt_end=*/true,
                                   gone, ip.media ? &ip.keys : nullptr, opts_.reuse_prompt_kv, max_tokens,
                                   ip.media ? 0u : prefix_hint);
  } catch (const PrefixSession::Cancelled& c) {
    outcome.cancelled = true;
    outcome.finish_reason = "length";
    outcome.usage.cached_tokens = c.restart;
    outcome.t_begun = steady_seconds();
    std::print(stderr, "request: cancelled (the client hung up or the server is stopping) in its prompt at {:d} of {:d}"
                       " ids\n", c.at, outcome.prompt_ids.size());
    std::fflush(stderr);
    return outcome;
  }
  outcome.usage.cached_tokens = outcome.prefix.restart;
  outcome.t_begun = steady_seconds();
  if (impl_->metrics) impl_->metrics->set_kv_usage(double(outcome.prompt_ids.size()) / max_len);
  try {
    generate_tail(r, prompt, max_tokens, store, outcome, emit, gone);
  } catch (...) {
    session.fail();
    throw;
  }
  if (session.enabled()) {
    std::print(stderr,
               "prefix: kind {} restart {:d} of {:d} kv_bytes {:d} restore_ms {:.1f} prefill_ms {:.1f}"
               " store_ms {:.1f} (after the first id {:.1f})\n",
               plan_kind_name(outcome.prefix.kind), outcome.prefix.restart,
               outcome.prompt_ids.size(), outcome.prefix.kv_bytes, outcome.prefix.restore_ms,
               outcome.prefix.prefill_ms, outcome.prefix.store_ms, outcome.prefix.deferred_store_ms);
    if (outcome.prefix.disk_entries != 0)
      std::print(stderr, "prefix: read {:d} entries ({:.1f} MB) back from disk in {:.1f} ms\n",
                 outcome.prefix.disk_entries, outcome.prefix.disk_bytes / 1e6, outcome.prefix.disk_ms);
    std::fflush(stderr);
  }
  // --max-num-seqs: a request cut by the slot's end, not its max_tokens, is said.
  if (!outcome.cancelled && outcome.finish_reason == "length" && max_tokens == budget)
    std::print(stderr, "request: reached the end of slot 0 ({:d} positions): finished with length\n", max_len);
  return outcome;
}

std::unique_ptr<LoopGuard> Server::make_guard(const Request& r, const std::string& prompt) const {
  if (!r.chat) return nullptr;
  const int64_t budget = r.reasoning_budget.value_or(opts_.reasoning_budget);
  // A request with ignore_eos is a fixed-length run (the repo's benches): the model may legitimately write new turns, so
  // no loop check - its explicit budget still holds.
  const bool detect = opts_.loop_guard && !r.ignore_eos;
  if (!detect && budget < 0) return nullptr;
  return std::make_unique<LoopGuard>(guard_tags(opts_.chat_format, prompt), detect, budget);
}

const std::vector<uint32_t>& Server::guard_close_ids(const std::string& close_text) {
  std::lock_guard<std::mutex> lock(impl_->prompt_mutex);   // the tokenizer is one thread's at a time
  if (impl_->guard_close_text != close_text || impl_->guard_close.empty()) {
    impl_->guard_close = deps_.tok.encode(close_text);
    impl_->guard_close_text = close_text;
  }
  return impl_->guard_close;
}

Sampling Server::request_sampling(const Request& r, const std::string& prompt, SeenIds& seen) {
  const GuardTags tags = guard_tags(opts_.chat_format, prompt);
  Sampling s = with_loop_default(r, default_presence_penalty(opts_.chat_format, tags.starts_thinking),
                                 opts_.override_presence);
  if (s.presence_exempt || s.frequency_exempt) {
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);   // the tokenizer is one thread's at a time
    if (!impl_->call_marks_read) {
      impl_->call_marks_read = true;
      for (const GuardSection& section : tags.sections) {
        if (section.kind != GuardSection::Call) continue;
        const std::vector<uint32_t> open = deps_.tok.encode(section.open), close = deps_.tok.encode(section.close);
        if (open.size() == 1 && close.size() == 1) impl_->call_marks.emplace(open[0], close[0]);
      }
    }
    if (!impl_->call_marks) {   // either marker is not one id: the server's penalties apply everywhere
      s.presence_exempt = s.frequency_exempt = false;
      return s;
    }
    seen.exempt_calls(impl_->call_marks->first, impl_->call_marks->second);
  }
  return s;
}

void Server::log_guard(const std::string& id, const Outcome& outcome) {
  for (const GuardVerdict& v : outcome.guard_notes) {
    if (v.kind == GuardVerdict::StopLoop)
      std::print(stderr, "loop guard: request {} stopped a {:d}-id cycle repeated {:d} times at {:d} of its output\n", id,
                 v.period, v.repeats, v.at);
    else if (v.budget)
      std::print(stderr, "thinking budget: request {} ended its thinking at {:d} of its output\n", id, v.at);
    else if (v.sentences)
      std::print(stderr, "loop guard: request {} ended its thinking: {:d} sentences each repeated {:d} or more times within {:d} ids"
                 "{} at {:d} of its output\n", id, v.sentences, v.repeats, kSentenceWindow,
                 v.accepted ? ", its drafts accepted almost whole" : "", v.at);
    else
      std::print(stderr, "loop guard: request {} ended its thinking: a {:d}-id cycle repeated {:d} times at {:d} of its output\n",
                 id, v.period, v.repeats, v.at);
  }
  if (!outcome.guard_notes.empty()) std::fflush(stderr);
}

// One request's text rules, the serial loop's and the scheduler's alike: each id's text through the streamer and the
// chat format's tool-call parser, content held back by the longest stop string less one byte, the stop
// strings, and the end-of-text rules. Every delta goes to `emit` in order.
struct Server::TextRouter {
  Outcome& out;
  std::unique_ptr<StreamerIface> streamer;
  std::unique_ptr<OutputParser> parser;
  std::vector<std::string> stops;
  std::function<void(const Delta&)> emit;
  std::string pending;   // content not yet emitted
  size_t hold = 0;
  // The loop guard / thinking budget of a chat request (null: none) and its verdict on the last id pushed.
  std::unique_ptr<LoopGuard> guard;
  GuardVerdict verdict;
  // A Messages API request (Request::messages_api): the ids generated up to the first output after the reasoning,
  // copied once and handed out with the next delta emitted (Delta::reasoning_ids).
  bool keep_reasoning_ids = false;
  bool reasoning_seen = false, reasoning_kept = false;
  std::vector<uint32_t> reasoning_ids;
  // tool_choice required or a named tool: the call written where the answer starts (null: neither). `banned`: the
  // ids the request's sampler masks (Sampling::banned points here).
  std::unique_ptr<ToolOpener> opener;
  std::vector<uint32_t> banned;
  // a greedy request with a ban on an engine that redraws banned ids (EngineIface::redraws_banned): its sampling with
  // the mask, for the redraw; the request itself stays on the device path
  std::optional<Sampling> masked;
  bool banned_id(uint32_t id) const { return std::ranges::find(banned, id) != banned.end(); }
  // Structured output (null: none): the request's grammar, moved on by every id the request consumes - generated, or
  // written by the server (a close of the reasoning, a call) before the engine draws the id after them.
  std::unique_ptr<grammar::Constraint> grammar;
  void consume(uint32_t id) {
    if (!grammar || grammar->off()) return;
    grammar->advance(id);
    if (grammar->off()) {
      std::print(stderr, "structured output: id {:d} at {:d} of the output is outside the request's grammar (a "
                         "written or end id); the rest of it is not constrained\n", id, out.out_ids.size());
      std::fflush(stderr);
    }
  }

  TextRouter(Outcome& o, std::unique_ptr<StreamerIface> s, std::unique_ptr<OutputParser> p,
             std::vector<std::string> stop, std::function<void(const Delta&)> e)
      : out(o), streamer(std::move(s)), parser(std::move(p)), stops(std::move(stop)), emit(std::move(e)) {
    if (!streamer) throw BadRequest("tokenizer did not provide a streamer");
    for (const std::string& st : stops) hold = std::max(hold, st.empty() ? 0U : st.size() - 1);
  }
  void flush_pending(bool final) {
    const size_t keep = final ? 0 : std::min(hold, pending.size());
    if (pending.size() <= keep) return;
    Delta d;
    d.kind = Delta::Content;
    d.text = pending.substr(0, pending.size() - keep);
    d.reasoning_ids = std::exchange(reasoning_ids, {});
    out.text += d.text;
    out.parsed.content += d.text;
    pending.erase(0, d.text.size());
    emit(d);
  }
  void route(const std::vector<Delta>& deltas) {
    for (const Delta& d : deltas) {
      if (d.kind == Delta::Reasoning) {
        reasoning_seen = true;
      } else {
        think_closed = true;
        if (keep_reasoning_ids && reasoning_seen && !reasoning_kept) {
          reasoning_kept = true;
          reasoning_ids = out.out_ids;
          out.reasoning_end = out.out_ids.size();
        }
      }
      if (d.kind == Delta::Content) {
        pending += d.text;
        continue;
      }
      flush_pending(true);
      if (d.kind == Delta::Reasoning) {
        out.parsed.reasoning += d.text;
        out.usage.reasoning_tokens = static_cast<uint32_t>(out.out_ids.size());
        out.t_reasoning_end = steady_seconds();
      } else {
        out.parsed.tool_calls.push_back(d.call);
        Delta call = d;
        call.reasoning_ids = std::exchange(reasoning_ids, {});
        emit(call);
        continue;
      }
      emit(d);
    }
  }
  void add_text(const std::string& text) {
    out.raw_text += text;
    if (parser) route(parser->push(text));
    else pending += text;
  }
  bool think_closed = false;
  // One generated id (already in out.out_ids): its text, then the stop strings. True when one ended the request.
  // `forced`: an id the server wrote (the close of the reasoning, a tool_choice call), which the guard reads for its
  // markers only; the opener was given the text of the server's ids before they were written.
  bool push_id(uint32_t id, bool is_eos, bool forced = false) {
    verdict = GuardVerdict{};
    if (!is_eos) {
      const std::string piece = streamer->push(id);
      if (!think_closed && piece == "</think>" && !out.out_ids.empty() && reasoning_seen &&
          out.raw_text.find("<think>") == std::string::npos) {
        out.think_close_pos = out.out_ids.size() - 1;
        think_closed = true;
      }
      add_text(piece);
      if (opener && !forced) opener->push(piece);
      if (guard) {
        if (forced) guard->push_forced(id, piece);
        else verdict = guard->push(id, piece);
      }
    }
    for (const std::string& stop : stops) {
      const size_t at = pending.find(stop);
      if (at != std::string::npos) {
        pending.erase(at);
        out.finish_reason = "stop";
        out.stop_sequence = stop;
        flush_pending(true);
        return true;
      }
    }
    flush_pending(false);
    return false;
  }
  // The end of a request that stopped on EOS (`eos_stop`), a stop string or the length.
  void finish(bool eos_stop) {
    if (out.finish_reason == "length") add_text(streamer->flush());
    if (parser && (eos_stop || out.finish_reason == "length")) route(parser->finish());
    flush_pending(true);
    if (eos_stop && !out.parsed.tool_calls.empty()) out.finish_reason = "tool_calls";
  }
};

std::string Server::structured_refusal(const Request& r) const {
  if (r.structured.json && opts_.chat_format.kind == ChatFormat::Kind::Inkling && r.chat)
    return "response_format: structured output is not supported for this model's chat format (Inkling 2 Mini)";
  return "";
}

std::unique_ptr<grammar::Constraint> Server::make_constraint(const Request& r, const std::string& prompt) {
  if (!r.structured.any()) return nullptr;
  OutputSpec spec;
  spec.out = r.structured;
  const ChatFormat::Kind kind = opts_.chat_format.kind;
  if (r.chat && kind == ChatFormat::Kind::Inkling) {   // calls in their own blocks: strict tools are not enforced
    if (!spec.out.json) return nullptr;
    throw BadRequest(structured_refusal(r));
  }
  std::lock_guard<std::mutex> lock(impl_->prompt_mutex);   // the tokenizer is one thread's at a time
  const auto one = [&](const char* text) -> std::optional<uint32_t> {
    const std::vector<uint32_t> ids = deps_.tok.encode(text);
    return ids.size() == 1 ? std::optional<uint32_t>(ids[0]) : std::nullopt;
  };
  if (r.chat) {
    spec.tools = r.tools;
    spec.calls = kind == ChatFormat::Kind::Kolibri ? CallSyntax::HermesJson : CallSyntax::QwenXml;
    spec.calls_allowed = r.tools.is_array() && !r.tools.empty() && r.tool_choice != Request::ToolChoice::None;
    spec.starts_thinking = guard_tags(opts_.chat_format, prompt).starts_thinking;
    spec.opens_thinking = kind == ChatFormat::Kind::Kolibri || kind == ChatFormat::Kind::Mistral5;
    spec.markers.think_open = one(kind == ChatFormat::Kind::Mistral5 ? "[THINK]" : "<think>");
    spec.markers.think_close = one(kind == ChatFormat::Kind::Mistral5 ? "[/THINK]" : "</think>");
    spec.markers.call_open = one(kind == ChatFormat::Kind::Mistral5 ? "[TOOL_CALLS]" : "<tool_call>");
    spec.markers.call_close = kind == ChatFormat::Kind::Mistral5 ? std::nullopt : one("</tool_call>");
    if ((spec.starts_thinking || spec.opens_thinking) && !spec.markers.think_close)
      throw BadRequest("structured output: the model's close of its reasoning is not one token");
  } else {
    spec.out.strict_tools.clear();
  }
  spec.markers.eos = opts_.eos_ids;
  if (!impl_->tokens) {
    impl_->tokens = deps_.tok.token_table();
    if (!impl_->tokens) {   // each id's text, the format's markers and the EOS ids marked
      const uint32_t n = deps_.tok.vocab_used();
      std::vector<std::string> bytes(n);
      std::vector<uint8_t> marker(n, 0);
      for (uint32_t id = 0; id < n; ++id) bytes[id] = deps_.tok.decode({id});
      for (const std::optional<uint32_t>& m : {spec.markers.think_open, spec.markers.think_close,
                                               spec.markers.call_open, spec.markers.call_close})
        if (m && *m < n) marker[*m] = 1;
      for (const uint32_t id : opts_.eos_ids)
        if (id < n) marker[id] = 1;
      impl_->tokens = grammar::TokenTable::make(std::move(bytes), std::move(marker));
    }
  }
  const std::string key = output_grammar_key(spec);
  std::shared_ptr<const grammar::Grammar>& g = impl_->grammars[key];
  if (!g) {
    try {
      g = output_grammar(spec);
    } catch (const SchemaError& e) {
      impl_->grammars.erase(key);
      throw BadRequest(e.what());
    }
    if (impl_->grammars.size() > Impl::kGrammars) {   // the oldest by key order is as good as any: drop all but this
      std::shared_ptr<const grammar::Grammar> keep = g;
      impl_->grammars.clear();
      impl_->grammars[key] = keep;
      return std::make_unique<grammar::Constraint>(keep, impl_->tokens);
    }
  }
  return std::make_unique<grammar::Constraint>(g, impl_->tokens);
}

void Server::tool_choice_setup(const Request& r, const std::string& prompt, TextRouter& text, Sampling& s,
                               bool redraws) {
  using C = Request::ToolChoice;
  if (!r.chat || r.tool_choice == C::Auto) return;
  if (r.tool_choice == C::None) {
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);   // the tokenizer is one thread's at a time
    for (const std::string& marker : tool_call_markers(opts_.chat_format))
      if (const std::vector<uint32_t> ids = deps_.tok.encode(marker); ids.size() == 1) text.banned.push_back(ids[0]);
  } else {
    text.opener = std::make_unique<ToolOpener>(opts_.chat_format, prompt, r.tool_choice_name);
  }
  if (r.tool_choice != C::None && text.opener->banned().empty()) return;
  if (s.greedy && redraws) {
    text.masked = s;
    text.masked->ban(text.banned);
  } else {
    s.ban(text.banned);
  }
}

std::vector<uint32_t> Server::tool_open_ids(TextRouter& text) {
  const std::string call = text.opener->take();
  std::lock_guard<std::mutex> lock(impl_->prompt_mutex);
  for (const std::string& marker : text.opener->banned())
    if (const std::vector<uint32_t> ids = deps_.tok.encode(marker); ids.size() == 1) text.banned.push_back(ids[0]);
  return deps_.tok.encode(call);
}

void Server::generate_tail(const Request& r, const std::string& prompt, uint32_t max_tokens,
                           const std::shared_ptr<SessionStore>& store, Outcome& outcome, const std::function<void(const Delta&)>& emit,
                           std::function_ref<bool()> gone) {
  PrefixSession& session = *impl_->prefix;
  // A request with a repetition, presence or frequency penalty carries the distinct ids of its prompt and of every id
  // consumed so far (and the counts of the generated ones), for the host sampler (before temperature / top-k / top-p).
  SeenIds seen;
  Sampling sampling = request_sampling(r, prompt, seen);
  const bool penalised = sampling.penalised();
  if (penalised) {
    for (uint32_t id : outcome.prompt_ids) seen.add(id);
    sampling.penalise(seen);
  }
  // Chat: the text goes through the tool-call parser of the model's format (server/chat_format.h). Qwen: with
  // thinking on, the prompt ends in "<think>\n" and the output opens with reasoning.
  TextRouter text(outcome, deps_.tok.streamer(),
                  r.chat ? make_output_parser(opts_.chat_format, prompt, r.template_kwargs, r.tools) : nullptr, r.stop,
                  emit);
  text.guard = make_guard(r, prompt);
  text.keep_reasoning_ids = r.messages_api;
  text.grammar = make_constraint(r, prompt);
  if (text.grammar) sampling.constrain(*text.grammar);
  tool_choice_setup(r, prompt, text, sampling, deps_.engine.redraws_banned());
  // A speculative step's drafts verified and kept, for the loop guard (looping text is accepted almost whole) and
  // --metrics.
  Metrics* const metrics = impl_->metrics.get();
  const auto guard_step = [&](uint32_t drafted, uint32_t kept) {
    if (metrics) {
      metrics->spec_step(drafted, kept);
      outcome.spec_step(drafted, kept);
    }
    if (text.guard) text.guard->step(drafted, kept);
  };

  outcome.finish_reason = "length";
  bool eos_stop = false;
  std::optional<AdaptiveK> policy;   // --spec mtp or external lookup
  // with MTP a step yields a burst of ids; the loop below still sees them one
  // at a time, and ids past a stop are handed back with truncate_to() after it.
  const bool speculative = deps_.engine.mtp_k() > 0;
  // with external lookup the burst comes from step_drafts(), its drafts from the
  // matcher, which holds exactly the prompt and every id consumed so far (the pending id x
  // is indexed when the engine hands it to the proposer: it is consumed next, always).
  const bool lookup = opts_.spec_lookup;
  if (lookup) {
    lookup_begin(impl_->lookup, impl_->lookup_history, opts_.lookup_history, outcome.prompt_ids);
    AdaptiveKOptions o = opts_.lookup_adaptive;
    o.max_k = std::min(o.max_k, deps_.engine.verify_k());
    policy.emplace(o);
  }
  // prompt lookup inside DFlash indexes the matcher as external lookup does; the DFlash iterations' K comes from the
  // --spec mtp policy below.
  const bool dflash_lookup = opts_.spec_dflash_lookup;
  // lookup inside MTP - the same matcher and policy; its MTP iterations keep the per-step choice below.
  const bool mtp_lookup = opts_.spec_mtp_lookup;
  if (dflash_lookup || mtp_lookup) {
    lookup_begin(impl_->lookup, impl_->lookup_history, opts_.lookup_history, outcome.prompt_ids);
    impl_->lookup_in_dflash->reset(store ? store->client() : SessionStore::Client{},
                                   mtp_lookup);
  }
  bool burst_head_indexed = false;   // burst[0] went into the matcher in the proposer
  // --spec mtp keeps one policy per request, fed only by this request's own
  // acceptance, so the K sequence (and a seeded request's output) is reproducible.
  // a greedy request's drafts chosen every iteration (server::StepK) where the engine can.
  std::optional<StepK> step_k;
  if (speculative && opts_.mtp_auto && impl_->step_k && sampling.greedy && !lookup && !dflash_lookup) {
    StepKOptions o;
    o.max_k = std::min(opts_.mtp_adaptive.max_k, deps_.engine.mtp_k());
    o.cost = opts_.mtp_adaptive.cost;
    o.live = opts_.mtp_adaptive.live;
    step_k.emplace(o, impl_->draft_calib);
  } else if (speculative && opts_.mtp_auto) {
    AdaptiveKOptions o = opts_.mtp_adaptive;
    o.max_k = std::min(o.max_k, deps_.engine.mtp_k());
    policy.emplace(o);
  }
  std::vector<uint32_t> burst;
  size_t burst_at = 0;
  // TextRouter::masked: a run freshly returned is cut just before its first banned id (never the pending id, which
  // the redraw before each engine call settles), which the next call's redraw then replaces
  const auto cut_banned = [&] {
    if (!text.masked || burst_at != 0) return;
    for (size_t i = 1; i < burst.size(); ++i)
      if (text.banned_id(burst[i])) {
        deps_.engine.truncate_to(deps_.engine.pos() - static_cast<uint32_t>(burst.size() - i));
        burst.resize(i);
        return;
      }
  };
  double t_decode = 0;   // when the first engine call returned
  PromptLookup& matcher = impl_->lookup;
  const auto next_lookup = [&]() -> uint32_t {
    if (burst_at == burst.size()) {
      const uint32_t k = policy->next();
      uint32_t proposed = 0;
      burst_head_indexed = false;
      burst = deps_.engine.step_drafts(sampling, [&](uint32_t pending) {
        if (burst_head_indexed) throw std::logic_error("EngineIface::step_drafts: propose twice");
        matcher.append(pending);
        burst_head_indexed = true;
        std::vector<uint32_t> d =
            k > 0 ? matcher.propose(k, opts_.lookup_min_match) : std::vector<uint32_t>{};
        if (k > 0 && sampling.grammar && !sampling.grammar->off()) {
          const uint32_t p[1] = {pending};
          std::vector<uint32_t> fp = sampling.grammar->forced_prefix(p, k);
          if (fp.size() > d.size()) d = std::move(fp);
        }
        proposed = static_cast<uint32_t>(d.size());
        return d;
      });
      burst_at = 0;
      if (burst.empty()) throw std::runtime_error("EngineIface::step_drafts returned no ids");
      if (burst.size() > size_t(proposed) + 1)
        throw std::runtime_error("EngineIface::step_drafts returned more ids than drafts + 1");
      policy->observe(proposed, uint32_t(burst.size() - 1));
      guard_step(proposed, uint32_t(burst.size() - 1));
    }
    cut_banned();
    const uint32_t id = burst[burst_at];
    if (burst_at > 0 || !burst_head_indexed) matcher.append(id);
    ++burst_at;
    return id;
  };
  // one iteration asks the policy first (the pending id indexed in the proposer, as next_lookup's); lookup
  // drafts feed the policy's STAY / EXIT, a DFlash iteration feeds AdaptiveK - each proposer learns from its own.
  // inside MTP the same, through step_drafts_or_chosen - an MTP iteration is the per-step choice (StepK,
  // begun before the engine call: begin() only resets the iteration, so a lookup iteration leaves StepK as it was)
  // or AdaptiveK's K.
  const char* const lookup_call =
      mtp_lookup ? "EngineIface::step_drafts_or_chosen" : "EngineIface::step_drafts_or_many";
  const auto next_lookup_inside = [&]() -> uint32_t {
    if (burst_at == burst.size()) {
      LookupInDFlash& lid = *impl_->lookup_in_dflash;
      const uint32_t pos = deps_.engine.pos();
      const uint32_t k = step_k ? step_k->begin(pos) : policy ? policy->next(pos) : deps_.engine.mtp_k();
      uint32_t proposed = 0;
      burst_head_indexed = false;
      // inside MTP, the head's round this iteration at the round costs: a lookup verify must beat it
      HeadRound head;
      if (mtp_lookup) {
        head.k = k;
        head.cost = deps_.engine.round_cost(pos, k);
        head.verify = [&, pos](uint32_t rows) { return deps_.engine.verify_cost(pos, rows); };
      }
      bool grammar_proposed = false;
      const EngineIface::Proposer propose = [&](uint32_t pending) {
        if (burst_head_indexed) throw std::logic_error(std::string(lookup_call) + ": propose twice");
        matcher.append(pending);
        burst_head_indexed = true;
        grammar_proposed = false;
        std::vector<uint32_t> d = lid.propose(matcher, 0, mtp_lookup ? &head : nullptr);
        const uint32_t lcap = deps_.engine.lookup_cap(sampling);
        if (d.empty() && sampling.grammar && !sampling.grammar->off()) {
          const uint32_t gcap = std::min(lcap, lid.options().max_k);
          if (gcap >= 2) {
            const uint32_t p[1] = {pending};
            std::vector<uint32_t> fp = sampling.grammar->forced_prefix(p, gcap);
            if (fp.size() >= 2) {
              d = std::move(fp);
              grammar_proposed = true;
            }
          }
        }
        if (d.size() > lcap) d.resize(lcap);
        proposed = static_cast<uint32_t>(d.size());
        return d;
      };
      if (mtp_lookup) {
        EngineIface::DraftChoice choose;
        if (step_k) choose = [&](uint32_t j, float p) { return step_k->choose(j, p); };
        // a short match the head confirms enters lookup (LookupInDFlash::candidate / confirmed).
        std::vector<uint32_t> cand;
        EngineIface::LookupConfirm confirm;
        confirm.candidate = [&]() {
          cand = lid.candidate(matcher);
          return cand;
        };
        if (store) {
          confirm.store_candidate = [&](uint32_t cap) {
            cand = lid.store_candidate(std::min(cap, deps_.engine.lookup_cap(sampling)));
            return cand;
          };
        }
        confirm.confirmed = [&]() {
          lid.confirmed();
          proposed = static_cast<uint32_t>(cand.size());
        };
        burst = deps_.engine.step_drafts_or_confirmed(sampling, k, propose, choose, confirm);
      } else {
        burst = deps_.engine.step_drafts_or_many(sampling, k, propose);
      }
      burst_at = 0;
      if (burst.empty()) throw std::runtime_error(std::string(lookup_call) + " returned no ids");
      const uint32_t kept = static_cast<uint32_t>(burst.size() - 1);
      if (proposed > 0) {
        if (kept > proposed) throw std::runtime_error(std::string(lookup_call) + " returned more ids than drafts + 1");
        if (!grammar_proposed) lid.observe(proposed, kept);
        guard_step(proposed, kept);
      } else if (step_k) {
        step_k->observe(kept);
        lid.observe_head(step_k->verified(), kept);
        guard_step(step_k->verified(), kept);
      } else if (policy) {
        const uint32_t made = deps_.engine.drafted(k);
        policy->observe(made, std::min(made, kept));
        lid.observe_head(made, kept);
        guard_step(made, kept);
      } else {   // a fixed K: no policy learns, the drafts are still counted
        const uint32_t made = deps_.engine.drafted(k);
        lid.observe_head(made, kept);
        if (metrics) {
          metrics->spec_step(made, kept);
          outcome.spec_step(made, kept);
        }
      }
    }
    cut_banned();
    const uint32_t id = burst[burst_at];
    if (burst_at > 0 || !burst_head_indexed) matcher.append(id);
    ++burst_at;
    return id;
  };
  const auto next_id = [&]() -> uint32_t {
    if (text.masked && burst_at == burst.size()) deps_.engine.redraw_banned(*text.masked);
    if (lookup) return next_lookup();
    if (dflash_lookup || mtp_lookup) return next_lookup_inside();
    if (!speculative) return deps_.engine.step(sampling);
    if (burst_at == burst.size() && step_k) {
      burst = deps_.engine.step_chosen(sampling, step_k->begin(deps_.engine.pos()),
                                       [&](uint32_t j, float p) { return step_k->choose(j, p); });
      burst_at = 0;
      if (burst.empty()) throw std::runtime_error("EngineIface::step_chosen returned no ids");
      step_k->observe(uint32_t(burst.size() - 1));
      guard_step(step_k->verified(), uint32_t(burst.size() - 1));
    } else if (burst_at == burst.size()) {
      const uint32_t k = policy ? policy->next(deps_.engine.pos()) : deps_.engine.mtp_k();
      burst = deps_.engine.step_many(sampling, k);
      burst_at = 0;
      if (burst.empty()) throw std::runtime_error("EngineIface::step_many returned no ids");
      const uint32_t made = deps_.engine.drafted(k);
      if (policy) policy->observe(made, std::min<uint32_t>(made, uint32_t(burst.size() - 1)));
      guard_step(made, uint32_t(burst.size() - 1));
    }
    cut_banned();
    return burst[burst_at++];
  };
  // One generated id's end-of-text rules (EOS, then its text and the stop strings): true when it ends the request.
  const auto take = [&](uint32_t id) {
    const bool is_eos = impl_->eos.contains(id);
    if (is_eos && !r.ignore_eos && outcome.out_ids.size() >= r.min_tokens) {
      outcome.finish_reason = "stop";
      eos_stop = true;
      return true;
    }
    outcome.out_ids.push_back(id);
    if (text.push_id(id, is_eos)) return true;
    if (text.verdict.kind == GuardVerdict::StopLoop) {   // the answer cycles: stop as truncated (finish_reason stays "length")
      outcome.guard_notes.push_back(text.verdict);
      return true;
    }
    return false;
  };
  // The reasoning ends here (a loop, or the thinking budget): the speculative run's ids the loop has not consumed go
  // back, the close text the model writes there goes through the decode replay - the path the prefix cache's last-id
  // replay takes, which every engine, drafter and card layout has - and its ids pass the text rules as the model's own.
  // The engine's pending id (sampled before the close) is dropped: the replay leaves the next one. The ids count against
  // max_tokens; a close that does not fit is left out. True when a stop string ended the request on the close.
  // A tool_choice call (ToolOpener) is written the same way where the answer starts - after the close when the server
  // writes one, in the same replay.
  uint32_t forced_total = 0;
  const auto write_ids = [&](const std::vector<uint32_t>& ids) -> bool {
    if (burst_at < burst.size())
      deps_.engine.truncate_to(deps_.engine.pos() - static_cast<uint32_t>(burst.size() - burst_at));
    burst.clear();
    burst_at = 0;
    burst_head_indexed = false;
    deps_.engine.ingest(ids);
    for (uint32_t id : ids) text.consume(id);   // before the draw: the id after them follows them in the grammar
    (void)deps_.engine.pending_id(sampling);   // a sampled request draws its next id from the replay's row now
    forced_total += static_cast<uint32_t>(ids.size());
    bool ended = false;
    for (uint32_t id : ids) {
      session.fed(id);
      if (penalised) seen.add_output(id);
      if (lookup || dflash_lookup || mtp_lookup) matcher.append(id);
      outcome.out_ids.push_back(id);
      if (text.push_id(id, false, /*forced=*/true)) {
        ended = true;
        break;
      }
    }
    if (text.guard) text.guard->end_forced();
    return ended;
  };
  // the call's ids after `ids`, where they fit
  const auto with_call = [&](std::vector<uint32_t> ids) {
    if (!text.opener || !text.opener->due()) return ids;
    const std::vector<uint32_t> call = tool_open_ids(text);
    if (outcome.out_ids.size() + ids.size() + call.size() <= max_tokens) ids.insert(ids.end(), call.begin(), call.end());
    return ids;
  };
  const auto force_close = [&]() -> bool {
    const GuardVerdict why = text.verdict;
    text.verdict = GuardVerdict{};
    const std::string& close_text = text.guard->tags().close_text;
    const std::vector<uint32_t>& close = guard_close_ids(close_text);
    if (close.empty() || outcome.out_ids.size() + close.size() > max_tokens) {
      text.guard->give_up();
      return false;
    }
    if (text.opener) text.opener->push(close_text);
    outcome.guard_notes.push_back(why);
    return write_ids(with_call(close));
  };
  const auto force_call = [&]() -> bool {
    const std::vector<uint32_t> ids = with_call({});
    return !ids.empty() && write_ids(ids);
  };
  // Thinking budget 0 on a model whose output opens in its reasoning: the close comes before the first id.
  // Flush any deferred prompt-end prefix snapshot before ingesting the closing tokens so the cached state
  // still matches the prompt end rather than post-close recurrent state.
  bool done = false;
  if (text.guard && text.guard->close_due_at_start() && max_tokens > 0 && !gone()) {
    // the deferred prompt-end snapshot is the state at the prompt's end: stored before the close moves the engine on
    // (stored after it, a later prompt restored there would read the close's ids twice)
    outcome.prefix.deferred_store_ms = session.store_deferred();
    text.verdict.kind = GuardVerdict::EndThinking;
    text.verdict.budget = true;
    done = force_close();
    if (outcome.t_first_token == 0) outcome.t_first_token = steady_seconds();
  } else if (text.opener && text.opener->due() && max_tokens > 0 && !gone()) {   // no reasoning: the call comes first
    outcome.prefix.deferred_store_ms = session.store_deferred();
    done = force_call();
    if (outcome.t_first_token == 0) outcome.t_first_token = steady_seconds();
  }
  // the prefill left the first id pending. It goes through the text rules - and out to a streaming client -
  // before the first decode step or proposer iteration runs; that call returns it first and the loop consumes it as
  // before, so the engine, the prefix session and the penalty's seen ids get the same calls in the same order. An id
  // that ends the request still runs that call when the session keeps generated KV.
  std::optional<uint32_t> first;
  const bool skip_last = opts_.reuse_prompt_kv || opts_.discard_generation;
  bool first_ends = false;
  if (max_tokens > 0 && !done && !gone()) {
    if (text.masked) deps_.engine.redraw_banned(*text.masked);
    first = deps_.engine.pending_id(sampling);
    if (first) {
      outcome.t_first_token = steady_seconds();
      emit(Delta{});   // the first id is out, whatever text it shows
      first_ends = take(*first);
      // A prompt-only cache never reuses a generated row.
      if (skip_last && (first_ends || forced_total + 1 == max_tokens)) done = true;
    }
  }
  // --metrics: the inter-token latency is per engine call that returns new ids (a speculative run's ids share one),
  // as vLLM's per engine step; t_step is the last such call's return (or the first id's).
  const bool bursts = speculative || lookup || dflash_lookup || mtp_lookup;
  double t_step = outcome.t_first_token;
  outcome.prefix.deferred_store_ms += session.store_deferred();
  outcome.prefix.store_ms += outcome.prefix.deferred_store_ms;
  uint32_t generated = 0;
  for (; !done && generated + forced_total < max_tokens; ++generated) {
    if (gone()) {   // the client hung up: stop here, the engine's state is every id fed so far
      outcome.cancelled = true;
      break;
    }
    if (skip_last && burst_at >= burst.size() && generated != 0 && generated + forced_total + 1 == max_tokens) {
      if (text.masked) deps_.engine.redraw_banned(*text.masked);
      if (const auto last = deps_.engine.pending_id(sampling)) {
        take(*last);
        break;
      }
    }
    const uint32_t id = next_id();
    // a new call, unless it only returned the peeked first id again
    if (metrics && (!bursts || burst_at == 1) && !(generated == 0 && first && burst.size() <= 1)) {
      const double now = steady_seconds();
      if (t_step != 0) metrics->inter_token(now - t_step);
      t_step = now;
      metrics->set_kv_usage(double(deps_.engine.pos()) / deps_.engine.max_len());
    }
    session.fed(id);
    if (penalised) seen.add_output(id);
    text.consume(id);
    bool taken = false;   // the peeked first id went through the text rules before the loop
    if (generated == 0) {
      t_decode = steady_seconds();
      if (first) {
        if (id != *first) throw std::logic_error("EngineIface::pending_id: the first decode call returned another id");
        if (first_ends) break;
        taken = true;
      } else {
        outcome.t_first_token = t_decode;
      }
    }
    if (!taken && take(id)) break;
    if (text.verdict.kind == GuardVerdict::EndThinking && force_close()) break;
    if (text.opener && text.opener->due() && force_call()) break;
  }
  if (dflash_lookup || mtp_lookup) outcome.session_lookup = impl_->lookup_in_dflash->session_counts;
  if (burst_at < burst.size())
    deps_.engine.truncate_to(deps_.engine.pos() - static_cast<uint32_t>(burst.size() - burst_at));
  if (outcome.cancelled) {   // as the scheduler's cancel: no end-of-text rules, no lookup history
    outcome.usage.completion_tokens = static_cast<uint32_t>(outcome.out_ids.size());
    std::print(stderr, "request: cancelled (the client hung up or the server is stopping) after {:d} generated ids\n",
               outcome.out_ids.size());
    std::fflush(stderr);
    return;
  }
  text.finish(eos_stop);
  outcome.usage.completion_tokens = static_cast<uint32_t>(outcome.out_ids.size());
  if (lookup) lookup_end(impl_->lookup_history, opts_.lookup_history, outcome.out_ids);
}

void Server::record_session(const Outcome& outcome) {
  const auto rec = opts_.session_recorder;
  if (!rec) return;
  std::thread([rec, prompt = outcome.prompt_ids, out = outcome.out_ids]() mutable {
    try {
      rec->record(prompt, out);
    } catch (const std::exception& error) {
      std::print(stderr, "b70-serve: session record failed: {}\n", error.what());
      std::fflush(stderr);
    }
  }).detach();
}

void Server::remember_turn(const Request& r, const Outcome& outcome) {
  if (!r.chat || outcome.cancelled) return;
  if (outcome.finish_reason != "stop" && outcome.finish_reason != "tool_calls") return;
  std::vector<uint32_t> rids;
  if (opts_.chat_format.kind == ChatFormat::Kind::Qwen4 && !outcome.parsed.reasoning.empty() &&
      outcome.think_close_pos && *outcome.think_close_pos > 0 &&
      *outcome.think_close_pos <= outcome.out_ids.size()) {
    rids.assign(outcome.out_ids.begin(), outcome.out_ids.begin() + ptrdiff_t(*outcome.think_close_pos));
  }
  impl_->reasoning_memory.remember(r.messages, outcome.parsed.content, outcome.parsed.tool_calls,
                                   outcome.parsed.reasoning, rids, r.tools);
}

void Server::finish_request() {
  if (!impl_->prefix->enabled()) return;
  try {
    const double ms = impl_->prefix->end();
    std::print(stderr, "prefix: request end, pos {:d}, store_ms {:.1f}\n", deps_.engine.pos(), ms);
    std::fflush(stderr);
  } catch (const std::exception& error) {
    std::print(stderr, "b70-serve: request-end snapshot failed: {}\n", error.what());
  }
}

namespace {

// llama.cpp server's per-request `timings` (llama-swap and similar front ends read their per-request rates from it):
// the prompt ids this request read (the prompt minus what the prefix cache restored) over arrival to the first token,
// queue wait and restore included, and the generated ids after the first over the time after it.
nlohmann::json timings_of(double t_start, double t_first_token, size_t prompt, size_t cached, size_t out) {
  const double t_end = steady_seconds();
  const double t_first = t_first_token == 0 ? t_start : t_first_token;
  const size_t read = prompt - std::min(cached, prompt);
  const double prompt_ms = 1e3 * (t_first - t_start), predicted_ms = 1e3 * (t_end - t_first);
  const size_t decoded = out > 1 ? out - 1 : 0;
  return {{"cache_n", prompt - read},
          {"prompt_n", read},
          {"prompt_ms", prompt_ms},
          {"prompt_per_second", prompt_ms > 0 ? 1e3 * double(read) / prompt_ms : 0.0},
          {"predicted_n", out},
          {"predicted_ms", predicted_ms},
          {"predicted_per_second", predicted_ms > 0 ? 1e3 * double(decoded) / predicted_ms : 0.0}};
}

// `body` (a JSON body, or one "data: {...}\n\n" stream frame) with `timings` added at its top level.
std::string with_timings(const std::string& body, const nlohmann::json& timings) {
  const bool frame = body.starts_with("data: ");
  const std::string json = frame ? body.substr(6, body.size() - 6 - 2) : body;
  nlohmann::json j = nlohmann::json::parse(json);
  j["timings"] = timings;
  return frame ? "data: " + j.dump() + "\n\n" : j.dump();
}

}  // namespace

void Server::log_request(const Request& r, const std::string& body, double t_start,
                         const Outcome& outcome) {
  const double t_end = steady_seconds();
  const double t_first = outcome.t_first_token == 0 ? t_start : outcome.t_first_token;
  // Every request's speeds on one line (always, with or without --log-requests): the prompt ids this request
  // read (the prompt minus what the prefix cache restored), timed from arrival to the first token - queue wait
  // and restore included - and the decode rate over the ids after the first one.
  {
    const size_t prompt = outcome.prompt_ids.size(), out = outcome.out_ids.size();
    const size_t cached = std::min<size_t>(outcome.usage.cached_tokens, prompt);
    const double first_s = t_first - t_start, decode_s = t_end - t_first;
    const double read_tps = first_s > 0 ? double(prompt - cached) / first_s : 0;
    const double gen_tps = (out > 1 && decode_s > 0) ? double(out - 1) / decode_s : 0;
    // The context the conversation now fills (prompt + generated ids) of what its card holds (max_len; with
    // --parallel replica the serving card's own).
    const size_t used = prompt + out;
    const size_t capacity = impl_->batch ? impl_->batch->slot_max_len(static_cast<uint32_t>(std::max(outcome.slot, 0)))
                                         : deps_.engine.max_len();
    std::string lookup_stats;
    if (opts_.session_lookup) {
      const auto& c = outcome.session_lookup;
      lookup_stats = std::format("; session lookup: {:d} entries, {:d} drafts, {:d} accepted",
                                 c.entries, c.drafted, c.accepted);
    }
    std::print(stderr,
               "request: prompt {:d} ids ({:d} cached, {:d} read), first token after {:.2f} s = {:.0f} t/s read;"
               " {:d} ids generated in {:.2f} s = {:.1f} t/s; context {:d} of {:d} ({:.0f} %){}{}\n",
               prompt, cached, prompt - cached, first_s, read_tps, out, decode_s, gen_tps, used, capacity,
               capacity ? 100.0 * double(used) / double(capacity) : 0.0,
               outcome.slot >= 0 ? (std::string(", slot ") + std::to_string(outcome.slot)).c_str() : "",
               lookup_stats);
    // The serial path's host stages to the first id, in ms from arrival. The prompt pass is its wall time with the
    // snapshot hooks inside it: an engine that stores mid-prompt block ends while the next chunks run (pp, tp) keeps
    // the cards busy through them, so their host time is not the first id's cost - shown as a figure within the pass.
    if (outcome.t_begun > 0 && outcome.t_first_token > 0) {
      const auto ms = [](double a, double b) { return 1e3 * (b - a); };
      const PrefixSession::Report& p = outcome.prefix;
      const double hooks = p.store_ms - p.deferred_store_ms;
      std::print(stderr,
                 "request: to the first id {:.1f} ms - parse and queue {:.1f}, template {:.1f}, tokenize {:.1f},"
                 " the previous request's store {:.1f}, prefix lookup {:.1f}, restore {:.1f}, prefill {:.1f} (snapshot store {:.1f} within it), prefix other {:.1f},"
                 " first id {:.1f}\n",
                 ms(t_start, t_first), ms(t_start, outcome.t_generate), ms(outcome.t_generate, outcome.t_rendered),
                 ms(outcome.t_rendered, outcome.t_encoded), ms(outcome.t_encoded, outcome.t_stored), p.plan_ms,
                 p.restore_ms, p.prefill_ms + hooks, hooks,
                 ms(outcome.t_stored, outcome.t_begun) - p.plan_ms - p.restore_ms - p.prefill_ms - hooks,
                 ms(outcome.t_begun, t_first));
    }
    std::fflush(stderr);
  }
  if (opts_.log_requests_dir.empty()) return;
  // An image part's URL is logged as its sha256 and its size, not the image: a request of screenshots would write
  // tens of MB a record, and the log would hold the pictures themselves.
  nlohmann::json request = nlohmann::json::parse(body, nullptr, false);
  if (request.is_object() && request.contains("messages") && request["messages"].is_array())
    for (nlohmann::json& m : request["messages"])
      if (m.is_object() && m.contains("content") && m["content"].is_array())
        for (nlohmann::json& part : m["content"]) {
          if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) continue;
          const std::string type = part["type"];
          if (type != "image_url" && type != "input_image" && type != "image") continue;
          if (part.contains("source") && part["source"].is_object())   // the Messages API's image block: its source
            for (const char* key : {"data", "url"}) {
              if (!part["source"].contains(key) || !part["source"][key].is_string()) continue;
              const std::string url = part["source"][key];
              part["source"][key] = {{"sha256", sha256_hex(url.data(), url.size())}, {"bytes", url.size()}};
            }
          for (const char* key : {"image_url", "image", "url", "base64"}) {
            if (!part.contains(key)) continue;
            nlohmann::json& v = part[key].is_object() && part[key].contains("url") ? part[key]["url"] : part[key];
            if (!v.is_string()) continue;
            const std::string& url = v.get_ref<const std::string&>();
            v = {{"sha256", sha256_hex(url.data(), url.size())}, {"bytes", url.size()}};
          }
        }
  nlohmann::json record = {
      {"t_start", t_start},
      {"t_first_token", t_first},
      {"t_end", t_end},
      {"endpoint", r.messages_api ? "/v1/messages" : r.chat ? "/v1/chat/completions" : "/v1/completions"},
      {"request", std::move(request)},
      {"prompt_ids", outcome.prompt_ids},
      {"out_ids", outcome.out_ids},
      {"response_text", outcome.raw_text},
  };
  if (outcome.usage.reasoning_tokens > 0) {   // the answer is the ids after them, from this time on
    record["reasoning_ids"] = outcome.usage.reasoning_tokens;
    record["t_reasoning_end"] = outcome.t_reasoning_end;
  }
  if (outcome.slot >= 0) record["slot"] = outcome.slot;   // which card (the serial record is unchanged)
  if (outcome.slot >= 0 && impl_->batch != nullptr && impl_->batch->overlaps_prefill())   // replica x slots: the card
    record["card"] = impl_->batch->card_of(static_cast<uint32_t>(outcome.slot));
  std::string name;
  name = std::format("/{:06d}.json",
   static_cast<unsigned long long>(++impl_->next_log));
  const std::string path = opts_.log_requests_dir + name;
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::print(stderr, "b70-serve: cannot write request log {}\n", path.c_str());
    return;
  }
  const std::string text = record.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  std::fwrite(text.data(), 1, text.size(), f);
  std::fclose(f);
}

void Server::meter(const Request& r, double t_start, const Outcome& outcome) {
  Metrics* const m = impl_->metrics.get();
  if (m == nullptr) return;
  Metrics::Request q;
  // vLLM's reasons: a cancel is an abort, the loop guard's stop in the answer a repetition, tool calls a stop
  const bool loop = std::any_of(outcome.guard_notes.begin(), outcome.guard_notes.end(),
                                [](const GuardVerdict& v) { return v.kind == GuardVerdict::StopLoop; });
  q.reason = outcome.cancelled ? "abort" : loop ? "repetition" : outcome.finish_reason == "length" ? "length" : "stop";
  q.prompt_tokens = outcome.usage.prompt_tokens;
  q.cached_tokens = outcome.usage.cached_tokens;
  q.generation_tokens = outcome.usage.completion_tokens;
  q.max_tokens = r.max_tokens;
  q.arrived = t_start;
  q.first_token = outcome.t_first_token;
  q.finished = steady_seconds();
  // it left the queue: the serial server's turn, the scheduler's grant (never granted: it waited to its end)
  q.scheduled = outcome.t_generate != 0 ? outcome.t_generate : outcome.t_granted != 0 ? outcome.t_granted : q.finished;
  q.prefix_cache = opts_.prefix_cache_bytes != 0;
  m->finished(q);
  if (!impl_->batch) m->set_kv_usage(0);
  if (impl_->tracer) trace(r, q, &outcome, nullptr);
}

void Server::meter_failed(const Request& r, double t_start, bool gone, const char* error) {
  if (!impl_->metrics) return;
  impl_->metrics->failed(gone ? "abort" : "error");
  if (!impl_->batch) impl_->metrics->set_kv_usage(0);
  if (impl_->tracer) {
    Metrics::Request q;
    q.reason = gone ? "abort" : "error";
    q.arrived = t_start;
    q.finished = q.scheduled = steady_seconds();
    trace(r, q, nullptr, error);
  }
}

void Server::trace(const Request& r, const Metrics::Request& q, const Outcome* o, const char* error) {
  // steady seconds to Unix nanoseconds: one pair of clock reads a request, here on its HTTP thread
  const double steady_now = steady_seconds();
  const int64_t unix_now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
  const auto ns = [&](double t) { return uint64_t(unix_now - int64_t((steady_now - t) * 1e9)); };
  const std::optional<TraceParent> parent = parse_traceparent(r.traceparent);
  const std::string trace_id = parent ? parent->trace_id : random_hex(16), root = random_hex(8);
  const std::string model = r.model.empty() ? opts_.served_model : r.model;
  // the OpenTelemetry GenAI conventions' names; b70.* for the engine's own
  nlohmann::json attrs = nlohmann::json::array({str_attr("gen_ai.operation.name", r.chat ? "chat" : "text_completion"),
                                                str_attr("gen_ai.request.model", model),
                                                str_attr("gen_ai.response.model", opts_.served_model),
                                                str_attr("b70.mode", mode_of(opts_.parallel_desc))});
  if (r.max_tokens) attrs.push_back(int_attr("gen_ai.request.max_tokens", *r.max_tokens));
  attrs.push_back(double_attr("gen_ai.request.temperature", r.sampling.greedy ? 0.0 : r.sampling.temperature));
  if (!r.sampling.greedy) attrs.push_back(double_attr("gen_ai.request.top_p", r.sampling.top_p));
  std::vector<nlohmann::json> spans;
  if (o != nullptr) {
    const int slot = std::max(o->slot, 0);
    const double first = q.first_token != 0 ? q.first_token : q.finished;
    const uint32_t cached = std::min(q.cached_tokens, q.prompt_tokens);
    attrs.push_back(int_attr("gen_ai.usage.input_tokens", q.prompt_tokens));
    attrs.push_back(int_attr("gen_ai.usage.output_tokens", q.generation_tokens));
    attrs.push_back(strs_attr("gen_ai.response.finish_reasons", {o->cancelled ? "abort" : o->finish_reason}));
    attrs.push_back(int_attr("b70.slot", slot));
    spans.push_back(otlp_span(trace_id, random_hex(8), root, "queue", 1, ns(q.arrived), ns(q.scheduled),
                              nlohmann::json::array({int_attr("b70.slot", slot)})));
    spans.push_back(otlp_span(trace_id, random_hex(8), root, "prompt", 1, ns(q.scheduled), ns(first),
                              nlohmann::json::array({int_attr("b70.prompt.ids", q.prompt_tokens),
                                                     int_attr("b70.prompt.computed_ids", q.prompt_tokens - cached),
                                                     bool_attr("b70.prefix_cache.on", q.prefix_cache),
                                                     bool_attr("b70.prefix_cache.hit", cached > 0),
                                                     int_attr("b70.prefix_cache.reused_ids", cached)})));
    nlohmann::json decode = nlohmann::json::array(
        {int_attr("b70.decode.ids", q.generation_tokens), str_attr("b70.finish_reason", q.reason)});
    if (o->spec_rounds != 0) {   // a drafter ran
      decode.push_back(int_attr("b70.spec.rounds", o->spec_rounds));
      decode.push_back(int_attr("b70.spec.drafted_ids", o->spec_drafted));
      decode.push_back(int_attr("b70.spec.accepted_ids", o->spec_accepted));
    }
    spans.push_back(otlp_span(trace_id, random_hex(8), root, "decode", 1, ns(first), ns(q.finished), std::move(decode)));
    if (o->images.count != 0)   // the images' decodes and tower runs, inside the queue span
      spans.push_back(otlp_span(trace_id, random_hex(8), root, "images", 1, ns(o->images.t_start), ns(o->images.t_end),
                                nlohmann::json::array({int_attr("b70.images.count", o->images.count),
                                                       int_attr("b70.images.encoded", o->images.encoded),
                                                       double_attr("b70.images.decode_ms", 1e3 * o->images.decode_s),
                                                       double_attr("b70.images.tower_ms", 1e3 * o->images.tower_s)})));
  } else {
    attrs.push_back(strs_attr("gen_ai.response.finish_reasons", {q.reason}));
  }
  spans.insert(spans.begin(), otlp_span(trace_id, root, parent ? parent->span_id : std::string(),
                                        (r.chat ? "chat " : "text_completion ") + model, 2, ns(q.arrived),
                                        ns(q.finished), std::move(attrs), error ? 2 : 0, error ? error : ""));
  impl_->tracer->push(std::move(spans));
}

std::vector<uint32_t> Server::prompt_ids(const Request& parsed) {
  const uint32_t max_len = impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len();
  std::vector<uint32_t> ids;
  std::vector<std::string> images;
  {
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);
    std::vector<PromptPiece> pieces;
    const std::string prompt = render_prompt(parsed, pieces, images);
    ids = pieces.empty() ? deps_.tok.encode(prompt) : deps_.tok.encode_pieces(pieces, /*reuse=*/false);
  }
  // each image's tokens from its header: nothing is decoded, no tower runs
  std::vector<VisionIface::Probe> probes;
  return probe_images(ids, images, max_len, probes);
}

// vLLM's /tokenize: {"prompt": text} as /v1/completions reads it, or {"messages": [...]} rendered as
// /v1/chat/completions renders them (the same parse, roles, template and kwargs) - the ids a request would prefill.
// The prompt always ends with the assistant turn's start: add_generation_prompt false and continue_final_message are
// refused.
void Server::you_make_me_wanna_meow(const httplib::Request& request, httplib::Response& response) {
  try {
    const nlohmann::json body = nlohmann::json::parse(request.body, nullptr, /*allow_exceptions=*/false);
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    if (body.contains("add_generation_prompt") && body.at("add_generation_prompt") == false)
      throw BadRequest("add_generation_prompt false is not supported: the prompt always ends with the assistant "
                       "turn's start, as a chat request's does");
    if (body.contains("continue_final_message") && body.at("continue_final_message") == true)
      throw BadRequest("continue_final_message is not supported: the prompt always ends with the assistant turn's "
                       "start, as a chat request's does");
    const Request parsed = parse_request(request.body, body.contains("messages"));
    const uint32_t max_len = impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len();
    const std::vector<uint32_t> ids = prompt_ids(parsed);
    response.set_content(nlohmann::json{{"count", ids.size()}, {"max_model_len", max_len}, {"tokens", ids}}.dump(),
                         "application/json");
  } catch (const BadRequest& error) {
    response.status = 400;
    response.set_content(error_body(error.what(), "invalid_request_error"), "application/json");
  } catch (const std::exception& error) {
    response.status = 500;
    response.set_content(server_error(error), "application/json");
  }
}

// vLLM's /detokenize: {"tokens": [ids]} -> {"prompt": text}, special tokens kept (the text the ids are).
void Server::you_make_me_wanna_hiss(const httplib::Request& request, httplib::Response& response) {
  try {
    const nlohmann::json body = nlohmann::json::parse(request.body, nullptr, /*allow_exceptions=*/false);
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    if (!body.contains("tokens") || !body.at("tokens").is_array()) throw BadRequest("tokens must be an array of ids");
    const uint32_t vocab = deps_.tok.vocab_used();
    std::vector<uint32_t> ids;
    for (const nlohmann::json& id : body.at("tokens")) {
      if (!id.is_number_integer() || id.get<int64_t>() < 0 || id.get<int64_t>() >= vocab)
        throw BadRequest("tokens must be ids in [0, " + std::to_string(vocab) + "), got " + id.dump());
      ids.push_back(id.get<uint32_t>());
    }
    response.set_content(nlohmann::json{{"prompt", deps_.tok.decode(ids)}}.dump(), "application/json");
  } catch (const BadRequest& error) {
    response.status = 400;
    response.set_content(error_body(error.what(), "invalid_request_error"), "application/json");
  } catch (const std::exception& error) {
    response.status = 500;
    response.set_content(server_error(error), "application/json");
  }
}

bool is_loopback(const std::string& address) {
  const std::string v4 = address.starts_with("::ffff:") ? address.substr(7) : address;
  return address == "::1" || v4.starts_with("127.");
}

namespace {
std::string hex(const std::array<uint8_t, 32>& d, size_t n) {
  std::string out;
  for (size_t i = 0; i < n; ++i) out += std::format("{:02x}", d[i]);
  return out;
}
}  // namespace

std::string export_digest(const std::string& snapshot) {
  namespace fs = std::filesystem;
  const auto read = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  const fs::path dir(snapshot);
  if (!fs::is_regular_file(dir / "config.json")) return "";
  std::string bytes = "config.json\n" + read(dir / "config.json");
  if (fs::is_regular_file(dir / "model.safetensors.index.json")) {
    bytes += "model.safetensors.index.json\n" + read(dir / "model.safetensors.index.json");
  } else {
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(dir))
      if (e.path().extension() == ".safetensors")
        files.push_back(std::format("{} {:d}", e.path().filename().string(), fs::file_size(e.path())));
    std::ranges::sort(files);
    for (const std::string& f : files) bytes += f + "\n";
  }
  return hex(sha256(bytes.data(), bytes.size()), 32);
}

std::string system_fingerprint(const std::map<std::string, std::string>& setup) {
  std::string bytes;
  for (const auto& [key, value] : setup) bytes += key + "=" + value + "\n";
  return std::string("b70-") + B70_VERSION + "-" + hex(sha256(bytes.data(), bytes.size()), 8);
}

// The settings of the server's own options (Reconfigure's comment): applied to opts_ or refused into `done`, and taken
// out of `settings`. Values as on the command line: a string or a non-negative integer, spec-fixed-k also true / false.
void Server::own_settings(nlohmann::json& settings, Reconfigured& done) {
  const bool several = impl_->batch != nullptr;
  const auto take = [&settings](const char* key) {
    std::optional<nlohmann::json> v;
    if (settings.contains(key)) {
      v = settings.at(key);
      settings.erase(key);
    }
    return v;
  };
  // "auto" (std::nullopt), a whole number, or no value (`ok` false)
  const auto number = [](const nlohmann::json& v, bool& ok) -> std::optional<uint64_t> {
    ok = true;
    if (v.is_number_unsigned() || (v.is_number_integer() && v.get<int64_t>() >= 0)) return v.get<uint64_t>();
    const std::string s = v.is_string() ? v.get<std::string>() : std::string();
    if (s == "auto") return std::nullopt;
    if (s.empty() || s.size() > 9 || s.find_first_not_of("0123456789") != std::string::npos) ok = false;
    return ok ? std::optional<uint64_t>(std::stoull(s)) : std::nullopt;
  };
  const auto gib = [](size_t bytes) { return std::to_string(bytes >> 30); };
  if (const auto v = take("prefix-cache-gb")) {
    bool ok = false;
    const std::optional<uint64_t> gb = number(*v, ok);
    const size_t bytes = gb ? size_t(*gb) << 30 : impl_->prefix_bytes_started;
    if (!ok || (gb && *gb > (size_t(1) << 20))) {
      done.refused.push_back({"prefix-cache-gb", "expects auto or a whole number of GiB, as on the command line"});
    } else if (bytes > impl_->prefix_bytes_started) {
      done.refused.push_back(
          {"prefix-cache-gb", impl_->prefix_bytes_started == 0
                                  ? std::string("this server started with the prefix cache off and set aside no pinned "
                                                "host memory for it; a cache needs a restart")
                                  : "this server set aside " + gib(impl_->prefix_bytes_started) +
                                        " GiB of pinned host memory at startup; a larger cache needs a restart"});
    } else {
      if (bytes != opts_.prefix_cache_bytes) done.applied.push_back({"prefix-cache-gb", gib(opts_.prefix_cache_bytes), gib(bytes)});
      opts_.prefix_cache_bytes = bytes;
    }
  }
  if (const auto v = take("prefix-cache-disk-gb")) {
    bool ok = false;
    const std::optional<uint64_t> gb = number(*v, ok);
    const size_t bytes = gb ? size_t(*gb) << 30 : impl_->disk_cap_started;
    if (impl_->disk_cap_started == 0) {
      done.refused.push_back({"prefix-cache-disk-gb", "this server started without --prefix-cache-disk; the disk tier needs a "
                                                       "restart"});
    } else if (!ok || (gb && (*gb == 0 || *gb > (size_t(1) << 20)))) {
      done.refused.push_back({"prefix-cache-disk-gb", "expects auto or a whole number of GiB above 0, as on the command line"});
    } else {
      if (bytes != opts_.prefix_disk.cap_bytes)
        done.applied.push_back({"prefix-cache-disk-gb", gib(opts_.prefix_disk.cap_bytes), gib(bytes)});
      opts_.prefix_disk.cap_bytes = bytes;
      opts_.prefix_disk.cap_why = "reconfigured";
    }
  }
  const std::string one_at_a_time = "switches in place on a server of several requests only; this one serves one at a "
                                    "time";
  if (const auto v = take("prefill-chunk")) {
    bool ok = false;
    const std::optional<uint64_t> rows = number(*v, ok);
    std::string why = !several ? one_at_a_time
                      : !ok || (rows && *rows == 0) ? "expects auto or a number of prompt rows"
                      : rows ? prefill_chunk_refusal(uint32_t(*rows), *impl_->batch) : std::string();
    if (!why.empty()) {
      done.refused.push_back({"prefill-chunk", why});
    } else {
      const uint32_t to = rows ? uint32_t(*rows) : 0;
      const auto name = [](uint32_t r) { return r != 0 ? std::to_string(r) : std::string("auto"); };
      if (to != opts_.prefill_chunk) done.applied.push_back({"prefill-chunk", name(opts_.prefill_chunk), name(to)});
      opts_.prefill_chunk = to;
    }
  }
  if (const auto v = take("spec-fixed-k")) {
    const std::string s = v->is_string() ? v->get<std::string>() : std::string();
    const bool on = (v->is_boolean() && v->get<bool>()) || s == "true" || s == "on";
    const bool off = (v->is_boolean() && !v->get<bool>()) || s == "false" || s == "off";
    if (!several) {
      done.refused.push_back({"spec-fixed-k", one_at_a_time});
    } else if (!on && !off) {
      done.refused.push_back({"spec-fixed-k", "expects true or false (on / off)"});
    } else {
      const auto name = [](bool b) { return std::string(b ? "on" : "off"); };
      if (on != opts_.mtp_adaptive.fixed) done.applied.push_back({"spec-fixed-k", name(opts_.mtp_adaptive.fixed), name(on)});
      opts_.mtp_adaptive.fixed = on;
    }
  }
}

// POST /v1/control/reconfigure: the request takes its turn in the queue (the requests before it finish, those after it
// wait), the settings are applied, the server's speculative state is derived again and the prefix cache emptied - as
// a server started with the new settings would begin - and one line on the log says what changed. On a server of
// several requests every slot also goes back to the state the load left (the engine's reset_to_load) and the scheduler
// starts again over the new settings.
void Server::reconfigure(const httplib::Request& request, httplib::Response& response) {
  const auto refuse = [&response](int status, const std::string& message, const char* type) {
    response.status = status;
    response.set_content(error_body(message, type), "application/json");
  };
  if (!is_loopback(request.remote_addr))
    return refuse(403, "reconfigure answers clients on this machine only (a loopback address)", "permission_error");
  nlohmann::json body = nlohmann::json::parse(request.body, nullptr, /*allow_exceptions=*/false);
  if (!body.is_object())
    return refuse(400, "request body must be a JSON object of settings named as the flags, e.g. {\"spec\": \"off\"}",
                  "invalid_request_error");
  if (!opts_.reconfigure)
    return refuse(409, "this server switches no setting in place; restart it with the new flags", "invalid_request_error");
  uint64_t ticket = 0;
  if (impl_->batch) {
    (void)batch_turn(/*if_idle=*/false);
  } else {
    (void)acquire(ticket, /*queue=*/false);
    wait_stored();
  }
  try {
    Reconfigured own;
    own_settings(body, own);
    const bool fixed = opts_.mtp_adaptive.fixed;   // the callback's speculative options leave --spec-fixed-k as set
    Reconfigured done = opts_.reconfigure(body, opts_);
    opts_.mtp_adaptive.fixed = fixed;
    done.applied.insert(done.applied.end(), own.applied.begin(), own.applied.end());
    done.refused.insert(done.refused.end(), own.refused.begin(), own.refused.end());
    if (!done.applied.empty()) {
      impl_->lookup.clear();
      impl_->lookup_history.clear();
      impl_->draft_calib = DraftCalib{};
      if (impl_->batch) {
        restart_scheduler();
      } else {
        configure_spec();
        impl_->prefix.reset();
        impl_->prefix = over_disk(disk_of(opts_), true, impl_->disk_off, [&](const DiskConfig* disk) {
          return std::make_unique<PrefixSession>(deps_.engine, opts_.prefix_cache_bytes, opts_.prefix_alloc, disk,
                                                 opts_.recompute_answers);
        });
      }
      std::string what;
      for (const Change& c : done.applied)
        what += (what.empty() ? "" : ", ") + std::format("--{} {} -> {}", c.setting, c.from, c.to);
      // A setting of the fingerprint's setup (spec, spec-max ...) changes the fingerprint; switched back to the value it
      // started with (a change names it resolved: --spec auto as mtp), the fingerprint is the started one again.
      bool setup_changed = false;
      for (const Change& c : done.applied)
        if (auto it = opts_.fingerprint_setup.find(c.setting); it != opts_.fingerprint_setup.end()) {
          const std::string& started = impl_->started_from.try_emplace(c.setting, c.from).first->second;
          it->second = c.to == started ? impl_->started_setup.at(c.setting) : c.to;
          setup_changed = true;
        }
      if (setup_changed) {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);   // handle() reads it as requests arrive
        impl_->fingerprint = system_fingerprint(opts_.fingerprint_setup);
      }
      const char* after = impl_->batch ? (opts_.prefix_cache_bytes ? " (every slot as loaded, the prefix cache empty)"
                                                                   : " (every slot as loaded)")
                                       : (opts_.prefix_cache_bytes ? " (the prefix cache starts empty)" : "");
      std::print(stderr, "b70-serve: reconfigured in place: {}{}\n", what, after);
      std::fflush(stderr);
    }
    nlohmann::json answer = json_struct::write(done);
    if (!done.applied.empty() && !impl_->disk_off.empty()) answer["warning"] = impl_->disk_off;
    response.set_content(answer.dump(), "application/json");
  } catch (const std::exception& error) {
    refuse(500, error.what(), "server_error");
  }
  if (impl_->batch) end_turn();
  else release();
}

// POST /v1/control/reset: the server as just loaded - the engine's reset_to_load (its sequence, its load plan; with
// several requests every slot's), the prefix cache emptied, prompt lookup's history and the drafter's calibration
// cleared - so a timed run starts cold without a reload. Refused while a request runs or waits (it would lose its
// state).
void Server::reset_to_load(const httplib::Request& request, httplib::Response& response) {
  const auto refuse = [&response](int status, const std::string& message, const char* type) {
    response.status = status;
    response.set_content(error_body(message, type), "application/json");
  };
  if (!is_loopback(request.remote_addr))
    return refuse(403, "reset answers clients on this machine only (a loopback address)", "permission_error");
  const char* running = "a request is running; reset once it has finished";
  if (impl_->batch) {
    if (!batch_turn(/*if_idle=*/true)) return refuse(409, running, "invalid_request_error");
  } else {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    if (impl_->next_ticket != impl_->serving) return refuse(409, running, "invalid_request_error");
    ++impl_->next_ticket;   // this call's turn: a request arriving now waits for it
  }
  if (!impl_->batch) wait_stored();
  try {
    const bool disk = disk_of(opts_) != nullptr;
    if (impl_->batch) {
      if (disk && impl_->slot_cache) impl_->slot_cache->cache().forget_disk();
      restart_scheduler();
    } else {
      deps_.engine.reset_to_load();
      configure_spec();
      impl_->lookup.clear();
      impl_->lookup_history.clear();
      impl_->draft_calib = DraftCalib{};
      if (disk && impl_->prefix->cache()) impl_->prefix->cache()->forget_disk();
      impl_->prefix.reset();
      impl_->prefix = over_disk(disk_of(opts_), true, impl_->disk_off, [&](const DiskConfig* disk) {
        return std::make_unique<PrefixSession>(deps_.engine, opts_.prefix_cache_bytes, opts_.prefix_alloc, disk,
                                               opts_.recompute_answers);
      });
    }
    std::print(stderr, "b70-serve: reset to the loaded state (the prefix cache starts empty{})\n",
               disk ? ", its disk copies deleted" : "");
    std::fflush(stderr);
    nlohmann::json answer = {{"status", "reset"}};
    if (!impl_->disk_off.empty()) answer["warning"] = impl_->disk_off;
    response.set_content(answer.dump(), "application/json");
  } catch (const std::exception& error) {
    refuse(500, error.what(), "server_error");
  }
  if (impl_->batch) end_turn();
  else release();
}

Server::Prepared Server::prepare_images(const Request& r, std::function_ref<bool()> gone) {
  Prepared p;
  std::vector<std::string> images;
  std::vector<uint32_t> ids;
  {
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);
    std::vector<PromptPiece> pieces;
    p.prompt = render_prompt(r, pieces, images);
    ids = pieces.empty() ? deps_.tok.encode_prompt(p.prompt) : deps_.tok.encode_pieces(pieces, /*reuse=*/false);
  }
  std::vector<VisionIface::Probe> probes;
  (void)probe_images(ids, images, deps_.engine.max_len(), probes);
  const ImagePlace place(*this);
  p.ip = with_images(std::move(ids), images, probes, gone, p.times);
  return p;
}

// One request's reply in the shape of the route it came by: the OpenAI chat / completion objects and chunks, or the
// Messages API's message and events (server/anthropic.h).
struct Server::Reply {
  explicit Reply(std::string id) : id(std::move(id)) {}
  virtual ~Reply() = default;
  virtual std::string body(const Outcome& outcome, double t_start) = 0;
  virtual std::string start() = 0;   // the stream's frame before the first delta (none for a completion)
  virtual std::string delta(const Delta& d) = 0;
  virtual std::string end(const Outcome& outcome, double t_start) = 0;   // the stream's frames after the last delta
  const std::string id;
};

struct Server::OpenAIReply : Server::Reply {
  OpenAIReply(const Request& r, std::string id) : Reply(std::move(id)), r(r) {}
  std::string body(const Outcome& outcome, double t_start) override {
    const auto* prompt_ids = r.return_token_ids ? &outcome.prompt_ids : nullptr;
    const auto* out_ids = r.return_token_ids ? &outcome.out_ids : nullptr;
    return with_timings(completion_body(r, id, unix_time(), outcome.text, outcome.finish_reason, outcome.usage,
                                        prompt_ids, out_ids, r.chat ? &outcome.parsed : nullptr),
                        timings_of(t_start, outcome.t_first_token, outcome.prompt_ids.size(),
                                   outcome.usage.cached_tokens, outcome.out_ids.size()));
  }
  std::string start() override { return stream_frame_role(r, id, created); }
  std::string delta(const Delta& d) override {
    if (d.kind == Delta::Call) return stream_frame_tool_call(r, id, created, d.call, d.index);
    if (d.text.empty()) return "";
    if (d.kind == Delta::Reasoning) return stream_frame_reasoning(r, id, created, d.text);
    return stream_frame_text(r, id, created, d.text);
  }
  std::string end(const Outcome& outcome, double t_start) override {
    std::string out = with_timings(stream_frame_finish(r, id, created, outcome.finish_reason),
                                   timings_of(t_start, outcome.t_first_token, outcome.prompt_ids.size(),
                                              outcome.usage.cached_tokens, outcome.out_ids.size()));
    if (r.include_usage) out += stream_frame_usage(r, id, created, outcome.usage);
    return out;
  }
  const Request& r;
  const uint64_t created = unix_time();
};

struct Server::MessagesReply : Server::Reply {
  MessagesReply(Server& owner, const Request& r, std::string id)
      : Reply(id), owner(owner), r(r),
        stream(id, r.model, r.thinking_omitted, [s = &owner](const std::vector<uint32_t>& ids, const std::string& text) {
          return s->sign_thinking(ids, text);
        }) {}
  // the ids the thinking block is signed over: those up to the first output after it, else every one
  static std::vector<uint32_t> reasoning_ids(const Outcome& o) {
    return o.reasoning_end != 0 ? std::vector<uint32_t>(o.out_ids.begin(), o.out_ids.begin() + o.reasoning_end)
                                : o.out_ids;
  }
  std::string body(const Outcome& outcome, double) override {
    const std::string signature = outcome.parsed.reasoning.empty()
                                      ? std::string()
                                      : owner.sign_thinking(reasoning_ids(outcome), outcome.parsed.reasoning);
    return message_body(id, r.model, outcome.parsed, signature, r.thinking_omitted,
                        stop_reason(outcome.finish_reason, outcome.stop_sequence), outcome.usage);
  }
  std::string start() override { return stream.start(); }
  std::string delta(const Delta& d) override { return stream.delta(d); }
  std::string end(const Outcome& outcome, double) override {
    return stream.end(stop_reason(outcome.finish_reason, outcome.stop_sequence), outcome.usage, reasoning_ids(outcome));
  }
  Server& owner;
  const Request& r;
  MessagesStream stream;
};

std::unique_ptr<Server::Reply> Server::make_reply(const Request& r) {
  const uint64_t sequence = ++impl_->next_id;
  if (r.messages_api)
    return std::make_unique<MessagesReply>(*this, r, std::format("msg_{:016x}{:08x}", impl_->id_seed, sequence));
  return std::make_unique<OpenAIReply>(r, request_id(r.chat, sequence));
}

namespace {

// An error reply in the shape of the request's route: the OpenAI error object, or the Messages API's (its status
// mapped: server/anthropic.h).
void refuse(httplib::Response& response, bool messages, int status, const std::string& message, const std::string& type) {
  response.status = messages ? messages_status(status) : status;
  response.set_content(messages ? messages_error_body(status, message) : error_body(message, type), "application/json");
}
// A request the full queue refused: 503 server_overloaded, or with --max-queued-requests (`limited`) 429 and a
// Retry-After of 1 s - a place frees as soon as one running request ends, and the client's own back-off grows from there.
void refuse_full(httplib::Response& response, bool messages, bool limited, const std::string& message) {
  if (!limited) return refuse(response, messages, 503, message, "server_overloaded");
  response.set_header("Retry-After", "1");
  refuse(response, messages, 429, message, "rate_limit_exceeded");
}
std::string error_frame(bool messages, const std::string& message, const std::string& type) {
  return messages ? MessagesStream::error(400, message) : "data: " + error_body(message, type) + "\n\n";
}
// A request the engine failed (server_error logs its reason).
void refuse_failed(httplib::Response& response, bool messages, const std::exception& error) {
  const std::string body = server_error(error);
  response.status = 500;
  response.set_content(messages ? messages_error_body(500, error.what()) : body, "application/json");
}
std::string failed_frame(bool messages, const std::exception& error) {
  const std::string body = server_error(error);
  return messages ? MessagesStream::error(500, error.what()) : "data: " + body + "\n\n";
}
// The stream's last frame: OpenAI's [DONE]; the Messages API ends with message_stop (or its error event).
std::string stream_tail(bool messages) { return messages ? "" : kDone; }

// How long a Messages API stream may stay silent in a long prompt pass before a ping keeps it alive.
constexpr double kPingSeconds = 10;

}  // namespace

std::string Server::sign_thinking(const std::vector<uint32_t>& out_ids, const std::string& text) {
  // the ids before the model's close of its reasoning (all of them when it never closed it)
  const char* close_text = opts_.chat_format.kind == ChatFormat::Kind::Inkling ? "<|end_message|>" : "</think>";
  std::vector<uint32_t> close;
  {
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);   // the tokenizer is one thread's at a time
    close = deps_.tok.encode(close_text);
  }
  const auto end = close.empty() ? out_ids.end() : std::search(out_ids.begin(), out_ids.end(), close.begin(), close.end());
  return impl_->signer->sign(impl_->model_fingerprint, std::vector<uint32_t>(out_ids.begin(), end), text);
}

Request Server::parse_messages_request(const std::string& body) {
  size_t dropped = 0;
  std::string why;
  Request parsed = parse_messages(body, opts_.sampling_defaults.value_or(Sampling{}), [&](const ThinkingIn& in) {
    ThinkingKept kept;
    ThinkingSigner::Restored r;
    if (in.redacted) r.why = "a redacted_thinking block is not one this server writes";
    else r = impl_->signer->restore(impl_->model_fingerprint, in.signature, in.text);
    if (r.kind == ThinkingSigner::Restored::Dropped) {
      if (dropped++ == 0) why = r.why;
      return kept;
    }
    kept.keep = true;
    kept.text = std::move(r.text);
    // Qwen4's encoder writes the exact ids; the formats that render one text take the stored text
    if (r.kind == ThinkingSigner::Restored::FromIds && opts_.chat_format.kind == ChatFormat::Kind::Qwen4)
      kept.ids = std::move(r.ids);
    return kept;
  });
  if (dropped > 0) {
    std::print(stderr, "messages: {:d} thinking block{} left out of the prompt ({})\n", dropped, dropped == 1 ? "" : "s",
               why);
    std::fflush(stderr);
  }
  return parsed;
}

// POST /v1/messages/count_tokens: the prompt's ids as /v1/messages would prefill them.
void Server::count_tokens(const httplib::Request& request, httplib::Response& response) {
  try {
    const Request parsed = parse_messages_request(request.body);
    response.set_content(nlohmann::json{{"input_tokens", prompt_ids(parsed).size()}}.dump(), "application/json");
  } catch (const BadRequest& error) {
    refuse(response, true, 400, error.what(), "invalid_request_error");
  } catch (const std::exception& error) {
    refuse_failed(response, true, error);
  }
}

void Server::handle(const httplib::Request& request, httplib::Response& response, Route route) {
  const double t_start = steady_seconds();
  const bool messages = route == Route::Messages;
  Request parsed;
  try {
    parsed = messages ? parse_messages_request(request.body)
                      : parse_request(request.body, route == Route::Chat, opts_.sampling_defaults.value_or(Sampling{}));
  } catch (const BadRequest& error) {
    refuse(response, messages, 400, error.what(), "invalid_request_error");
    return;
  }
  if (const std::string why = structured_refusal(parsed); !why.empty()) {
    refuse(response, messages, 400, why, "invalid_request_error");
    return;
  }
  if (impl_->tracer) parsed.traceparent = request.get_header_value("traceparent");
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    parsed.system_fingerprint = impl_->fingerprint;
  }
  if (impl_->batch) {   // up to slots() requests at once
    handle_batched(request, response, parsed, t_start);
    return;
  }
  const Deadline deadline{opts_.request_timeout_s > 0 ? t_start + opts_.request_timeout_s : 0};

  // A request's images are read, decoded and encoded before it takes its turn: the requests behind it in the queue wait
  // for its prompt pass, not for its decodes and tower runs. A refusal then is a 400 (in the stream for a streaming
  // request, as generate's are), a full set of image places a 503.
  std::shared_ptr<Prepared> images;
  if (has_image_parts(parsed)) {
    std::string refused;
    try {
      images = std::make_shared<Prepared>(prepare_images(
          parsed, [&] { return stopping() || request.is_connection_closed() || deadline.passed(); }));
    } catch (const Busy& error) {
      refuse(response, messages, 503, error.what(), "server_overloaded");
      return;
    } catch (const BadRequest& error) {
      refused = error.what();
    } catch (const ClientGone& error) {
      if (deadline.passed() && !stopping()) return late_reply(response, parsed, t_start);
      meter_failed(parsed, t_start, true, error.what());
      refuse_failed(response, messages, error);
      return;
    } catch (const std::exception& error) {   // the tower failed
      meter_failed(parsed, t_start, false, error.what());
      refuse_failed(response, messages, error);
      return;
    }
    if (!refused.empty() && !parsed.stream) {
      refuse(response, messages, 400, refused, "invalid_request_error");
      return;
    }
    if (!refused.empty()) {
      response.set_chunked_content_provider("text/event-stream", [refused, messages](size_t, httplib::DataSink& sink) {
        const std::string frame = error_frame(messages, refused, "invalid_request_error") + stream_tail(messages);
        sink.write(frame.data(), frame.size());
        sink.done();
        return true;
      });
      return;
    }
  }

  uint64_t ticket = 0;
  switch (acquire(ticket, true, deadline.at)) {
    case Turn::Taken: break;
    case Turn::Full:
      return refuse_full(response, messages, opts_.queue_full_429,
                         "server busy: " + std::to_string(ticket) + " requests queued");
    case Turn::Late: return late_reply(response, parsed, t_start);
  }

  if (!parsed.stream) {
    try {
      SessionLookup::Request store_request(opts_.session_lookup.get());
      Outcome outcome = generate(parsed, store_request.store(), [](const Delta&) {},
                                 [&] { return stopping() || request.is_connection_closed() || deadline.passed(); },
                                 images.get());
      if (outcome.cancelled && deadline.passed() && !stopping()) outcome.finish_reason = "timeout";
      meter(parsed, t_start, outcome);
      log_request(parsed, request.body, t_start, outcome);
      remember_turn(parsed, outcome);
      record_session(outcome);
      const std::unique_ptr<Reply> reply = make_reply(parsed);
      log_guard(reply->id, outcome);
      response.set_content(reply->body(outcome, t_start), "application/json");
      finish_request();
    } catch (const BadRequest& error) {
      refuse(response, messages, 400, error.what(), "invalid_request_error");
    } catch (const ClientGone& error) {   // before its prompt pass
      if (deadline.passed() && !stopping()) {
        late_reply(response, parsed, t_start);
      } else {
        meter_failed(parsed, t_start, true, error.what());
        refuse_failed(response, messages, error);
      }
    } catch (const std::exception& error) {
      meter_failed(parsed, t_start, false, error.what());
      refuse_failed(response, messages, error);
    }
    drop_media();
    release();
    return;
  }

  response.set_header("Cache-Control", "no-cache");
  response.set_header("X-Accel-Buffering", "no");
  response.set_chunked_content_provider(
      "text/event-stream",
      [this, parsed, images, messages, body = request.body, t_start, deadline, closed = request.is_connection_closed](
          size_t, httplib::DataSink& sink) mutable {
        const std::unique_ptr<Reply> reply = make_reply(parsed);
        bool alive = true;   // every frame written so far went out
        double t_written = steady_seconds();
        const auto write = [&sink, &alive, &t_written](const std::string& frame) {
          if (frame.empty()) return alive;
          alive = sink.write(frame.data(), frame.size()) && alive;
          t_written = steady_seconds();
          return alive;
        };
        // The role frame (message_start) goes out with the first delta, after prefill, as vLLM
        // sends it: clients time prefill to the first chunk with `choices`
        // (llama-benchy's est_ppt), so a frame before prefill reads as ~0 ms.
        // The first id's delta may be empty (its text held back or a tag): the
        // role frame still goes out with it.
        bool role_sent = false;
        bool ok = false;
        const auto send_role = [&] {
          if (role_sent) return;
          role_sent = true;
          (void)write(reply->start());
        };
        // the Messages API's ping while the prompt pass writes nothing (asked with the cancel signal, at its snapshot
        // points)
        const auto ping = [&] {
          if (messages && !role_sent && steady_seconds() - t_written > kPingSeconds) (void)write(MessagesStream::ping());
        };
        SessionLookup::Request store_request(opts_.session_lookup.get());
        try {
          Outcome outcome = generate(parsed, store_request.store(), [&](const Delta& d) {
            send_role();
            (void)write(reply->delta(d));
          }, [&] {
            ping();
            return !alive || stopping() || closed() || deadline.passed();
          }, images.get());
          if (outcome.cancelled && deadline.passed() && !stopping()) outcome.finish_reason = "timeout";
          meter(parsed, t_start, outcome);
          send_role();
          (void)write(reply->end(outcome, t_start));
          log_guard(reply->id, outcome);
          log_request(parsed, body, t_start, outcome);
          remember_turn(parsed, outcome);
          record_session(outcome);
          ok = true;
        } catch (const BadRequest& error) {
          (void)write(error_frame(messages, error.what(), "invalid_request_error"));
        } catch (const ClientGone& error) {   // before its prompt pass
          meter_failed(parsed, t_start, true, error.what());
          if (deadline.passed() && !stopping()) {
            Outcome late;
            late.finish_reason = "timeout";
            send_role();
            (void)write(reply->end(late, t_start));
          } else {
            (void)write(failed_frame(messages, error));
          }
        } catch (const std::exception& error) {
          meter_failed(parsed, t_start, false, error.what());
          (void)write(failed_frame(messages, error));
        }
        (void)write(stream_tail(messages));
        sink.done();
        // The next request renders and tokenizes its prompt while this one stores its request-end snapshot; it waits
        // for the store before it touches the engine (wait_stored).
        std::unique_lock<std::mutex> storing(impl_->store_mutex);
        release();
        if (ok) finish_request();
        drop_media();
        return true;
      });
}


// ---- the scheduler path -------------------------------------------------------------------------------
//
// One request under server::Scheduler. The scheduler's tick thread runs generate_tail's per-id rules for it in
// on_token / on_done (the streamer, the stop strings, the tool-call parser, the repetition penalty's seen ids) -
// the same steps in the same order as the serial loop - and queues the deltas; the request's own HTTP thread waits
// for them and writes them out. A write that fails (the client is gone) cancels the request: its slot is free at
// the next tick. So does a closed connection seen while it waits (queued, prefilling, or not
// streamed - nothing written to fail).
struct Server::BatchedRun {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Delta> deltas;   // mu
    bool done = false;          // mu
    // The tick thread's until done; the HTTP thread's after.
    Outcome out;
    Finish fin;
    SeenIds seen;
    std::unique_ptr<TextRouter> text;
    bool stopped = false;   // a stop string (or the loop guard) ended it
    uint32_t forced_left = 0;   // the close of the reasoning the scheduler is feeding: its ids still to come back
    std::string error;      // the end-of-request text rules threw (on_done): the request fails with it
    const char* kind = "none";   // the slot's prefix plan, read on the tick thread (PrefixSlots::last_kind)
    // --metrics: the last step that returned its ids (the inter-token latency); a speculative engine's steps come through
    // on_step, a plain one's are its ids
    double t_step = 0;
    bool stepped = false;
    // The scheduler's Job holds the callbacks, which hold this run: a weak reference back, no cycle.
    std::weak_ptr<Job> job;
    // One of Impl::runs from the submit until the run is gone (the scheduler and the HTTP thread both done with it).
    std::shared_ptr<void> counted;
};

std::shared_ptr<Server::BatchedRun> Server::submit_batched(const Request& r, std::function_ref<bool()> gone) {
  using Run = BatchedRun;
  std::shared_ptr<SessionLookup::Request> store_request;
  if (opts_.session_lookup)
    store_request = std::make_shared<SessionLookup::Request>(opts_.session_lookup.get());
  auto run = std::make_shared<Run>();
  Outcome& outcome = run->out;
  // A control route's turn: wait for it, then count the run (the route resets the scheduler only with none counted)
  // and read the scheduler under the same lock - before anything uses it. A text request does so on receipt and
  // counts as incoming while its prompt is rendered (an idle pass engine holds a request submitted meanwhile for this
  // one); an image request once its images are encoded, so neither a control route nor the pass engine waits on its
  // decodes and tower runs.
  Scheduler* sched = nullptr;
  const auto enter = [&] {
    {
      std::unique_lock<std::mutex> lock(impl_->state_mutex);
      impl_->queue_changed.wait(lock, [this] { return !impl_->turn; });
      ++impl_->runs;
      sched = impl_->sched.get();
    }
    run->counted = std::shared_ptr<void>(nullptr, [impl = impl_.get()](void*) {
      {
        std::lock_guard<std::mutex> lock(impl->state_mutex);
        --impl->runs;
      }
      impl->queue_changed.notify_all();
    });
  };
  struct Incoming {
    Scheduler* s = nullptr;
    ~Incoming() {
      if (s != nullptr) s->incoming(-1);
    }
  } incoming;
  const bool with_parts = has_image_parts(r);
  if (!with_parts) {
    enter();
    sched->incoming(1);
    incoming.s = sched;
  }
  std::string prompt;
  std::vector<std::string> images;
  std::vector<uint32_t> ids;
  uint32_t prefix_hint = 0;
  {
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);
    std::vector<PromptPiece> pieces;
    size_t prefix_piece_end = 0, prefix_char_end = 0;
    prompt = render_prompt(r, pieces, images, &prefix_piece_end, &prefix_char_end);
    if (!pieces.empty()) {
      if (images.empty() && prefix_piece_end > 0 && prefix_piece_end < pieces.size()) {
        std::vector<PromptPiece> head(pieces.begin(), pieces.begin() + ptrdiff_t(prefix_piece_end));
        std::vector<PromptPiece> tail(pieces.begin() + ptrdiff_t(prefix_piece_end), pieces.end());
        ids = deps_.tok.encode_pieces(head, /*reuse=*/false);
        prefix_hint = static_cast<uint32_t>(ids.size());
        const std::vector<uint32_t> rest = deps_.tok.encode_pieces(tail, /*reuse=*/false);
        ids.insert(ids.end(), rest.begin(), rest.end());
      } else {
        ids = deps_.tok.encode_pieces(pieces, /*reuse=*/false);
      }
    } else {
      ids = deps_.tok.encode(prompt);
      if (images.empty() && prefix_char_end > 0 && prefix_char_end < prompt.size()) {
        const std::vector<uint32_t> pfx = deps_.tok.encode(std::string_view(prompt).substr(0, prefix_char_end));
        if (!pfx.empty() && pfx.size() < ids.size() && std::equal(pfx.begin(), pfx.end(), ids.begin()))
          prefix_hint = static_cast<uint32_t>(pfx.size());
      }
    }
  }
  // the images' headers are read outside the prompt lock: another request's prompt is not held behind them
  const uint32_t max_len = impl_->batch->max_len();
  std::vector<VisionIface::Probe> probes;
  (void)probe_images(ids, images, max_len, probes);
  // An image request decodes and encodes its images before it takes a place in the queue, holding one of the image
  // places instead: text requests keep the queue's places while images are read.
  std::optional<ImagePlace> image_place;
  if (!images.empty()) image_place.emplace(*this);
  ImagePrompt ip = with_images(std::move(ids), images, probes, gone, outcome.images);
  image_place.reset();
  if (with_parts) enter();
  outcome.prompt_ids = std::move(ip.ids);
  if (outcome.prompt_ids.empty()) throw BadRequest("prompt encodes to zero tokens");
  if (outcome.prompt_ids.size() + 1 > max_len) {
    throw BadRequest("prompt is " + std::to_string(outcome.prompt_ids.size()) +
                     " tokens; max_model_len is " + std::to_string(max_len));
  }
  outcome.usage.prompt_tokens = static_cast<uint32_t>(outcome.prompt_ids.size());
  outcome.finish_reason = "length";
  // The deltas queue for the request's HTTP thread (the run owns its router: a raw pointer back, no cycle).
  run->text = std::make_unique<TextRouter>(
      outcome, deps_.tok.streamer(),
      r.chat ? make_output_parser(opts_.chat_format, prompt, r.template_kwargs, r.tools) : nullptr, r.stop,
      [rp = run.get()](const Delta& d) {
        std::lock_guard<std::mutex> lock(rp->mu);
        rp->deltas.push_back(d);
        rp->cv.notify_all();
      });
  run->text->guard = make_guard(r, prompt);
  run->text->keep_reasoning_ids = r.messages_api;

  SchedRequest sr;
  sr.prompt = outcome.prompt_ids;
  sr.keys = std::move(ip.keys);
  sr.media = std::move(ip.media);
  sr.max_tokens = r.max_tokens.value_or(UINT32_MAX);
  sr.min_tokens = r.min_tokens;
  sr.ignore_eos = r.ignore_eos;
  sr.split_last = r.chat && opts_.prefix_split_last;
  sr.prefix_hint = images.empty() ? prefix_hint : 0;
  sr.sampling = request_sampling(r, prompt, run->seen);
  if (store_request) sr.session_store = store_request->store();
  const bool penalised = sr.sampling.penalised();
  if (penalised) {
    for (uint32_t id : outcome.prompt_ids) run->seen.add(id);
    sr.sampling.penalise(run->seen);
  }
  run->text->grammar = make_constraint(r, prompt);
  if (run->text->grammar) sr.sampling.constrain(*run->text->grammar);
  tool_choice_setup(r, prompt, *run->text, sr.sampling, impl_->batch->redraws_banned());
  sr.masked = run->text->masked;
  const std::shared_ptr<Run> rp = run;   // the callbacks keep the run alive until the scheduler drops them
  const std::set<uint32_t>* eos = &impl_->eos;
  Metrics* const metrics = impl_->metrics.get();
  sr.on_token = [rp, eos, penalised, metrics](uint32_t id) {
    Outcome& o = rp->out;
    if (penalised) rp->seen.add_output(id);
    if (o.out_ids.empty() && o.t_first_token == 0) o.t_first_token = steady_seconds();
    if (metrics && rp->forced_left == 0 && (!rp->stepped || rp->t_step == 0)) {   // not the close's replayed ids
      const double now = steady_seconds();
      if (rp->t_step != 0) metrics->inter_token(now - rp->t_step);
      rp->t_step = now;
    }
    const bool is_eos = eos->count(id) != 0;
    o.out_ids.push_back(id);
    const bool forced = rp->forced_left > 0;
    rp->stopped = rp->text->push_id(id, is_eos, forced);
    if (forced && --rp->forced_left == 0 && rp->text->guard) rp->text->guard->end_forced();
    if (!rp->stopped && rp->text->verdict.kind == GuardVerdict::StopLoop) {   // the answer cycles: stop as truncated
      o.guard_notes.push_back(rp->text->verdict);
      rp->stopped = true;
    }
    return !rp->stopped;
  };
  // the grammar moves on as the slot consumes each id: the next step's rows are read after them
  if (run->text->grammar) sr.on_fed = [rp](uint32_t id) { rp->text->consume(id); };
  // A speculative iteration's drafts verified and kept, for the loop guard (looping text is accepted almost whole) and
  // --metrics.
  sr.on_step = [rp, metrics](uint32_t drafted, uint32_t kept) {
    if (metrics) {
      metrics->spec_step(drafted, kept);
      rp->out.spec_step(drafted, kept);
      rp->stepped = true;
      const double now = steady_seconds();
      if (rp->t_step != 0) metrics->inter_token(now - rp->t_step);
      rp->t_step = now;
    }
    if (rp->text->guard) rp->text->guard->step(drafted, kept);
  };
  // The reasoning is to end (a loop, or the thinking budget; before the first id with budget 0), or the answer starts
  // under tool_choice required or a named tool: the scheduler asks for the close's ids and the call's after them (the
  // serial loop's force_close / force_call), feeds them through the slot's decode replay and passes each to on_token.
  const auto close_due = [](const TextRouter& t) {
    return t.guard && (t.verdict.kind == GuardVerdict::EndThinking || t.guard->close_due_at_start());
  };
  sr.force_due = [rp, close_due] {
    const TextRouter& t = *rp->text;
    return close_due(t) || (t.opener && t.opener->due());
  };
  sr.take_forced = [this, rp, close_due](uint32_t room) -> std::vector<uint32_t> {
    TextRouter& t = *rp->text;
    std::vector<uint32_t> ids;
    if (close_due(t)) {
      GuardVerdict why = t.verdict;
      t.verdict = GuardVerdict{};
      if (why.kind != GuardVerdict::EndThinking) {
        why.kind = GuardVerdict::EndThinking;
        why.budget = true;
      }
      const std::string& close_text = t.guard->tags().close_text;
      ids = guard_close_ids(close_text);
      if (ids.empty() || ids.size() > room) {
        t.guard->give_up();
        return {};
      }
      if (t.opener) t.opener->push(close_text);
      rp->out.guard_notes.push_back(why);
    }
    if (t.opener && t.opener->due()) {
      const std::vector<uint32_t> call = tool_open_ids(t);
      if (ids.size() + call.size() <= room) ids.insert(ids.end(), call.begin(), call.end());
    }
    rp->forced_left = static_cast<uint32_t>(ids.size());
    for (uint32_t id : ids) t.consume(id);   // before the replay draws the id after them
    return ids;
  };
  PrefixSlots* const slot_cache = impl_->slot_cache.get();
  sr.on_done = [rp, slot_cache, store_request = std::move(store_request)](const Finish& fin) mutable {
    Outcome& o = rp->out;
    rp->fin = fin;
    o.cancelled = fin.reason == Finish::Cancelled;
    o.t_granted = fin.granted;
    // done is set whatever the text rules below throw - the HTTP thread waits for it.
    try {
      if (slot_cache && fin.slot >= 0) rp->kind = plan_kind_name(slot_cache->last_kind(uint32_t(fin.slot)));
      if (fin.reason == Finish::Stop || fin.reason == Finish::Length) {
        const bool eos_stop = fin.reason == Finish::Stop && !rp->stopped;
        if (eos_stop) {
          o.finish_reason = "stop";
          if (o.t_first_token == 0) o.t_first_token = steady_seconds();   // the EOS was the first id
        }
        rp->text->finish(eos_stop);
      }
      o.usage.completion_tokens = static_cast<uint32_t>(o.out_ids.size());
      o.usage.cached_tokens = fin.cached_tokens;
      o.session_lookup = fin.session_lookup;
    } catch (const std::exception& e) {
      rp->error = e.what();
    } catch (...) {
      rp->error = "the request's end failed";
    }
    store_request.reset();
    std::lock_guard<std::mutex> lock(rp->mu);
    rp->done = true;
    rp->cv.notify_all();
  };

  std::shared_ptr<Job> job;   // the scheduler holds the run's callbacks until on_done
  try {
    job = sched->submit(std::move(sr));
  } catch (const std::invalid_argument& error) {
    throw BadRequest(error.what());
  }
  if (!job) throw QueueFull("server busy: " + std::to_string(sched->waiting()) + " requests queued");
  run->job = job;
  return run;
}

void Server::cancel_batched(BatchedRun& run) {
  if (std::shared_ptr<Job> job = run.job.lock()) impl_->sched->cancel(job);
}

Server::Outcome Server::wait_batched(BatchedRun& r, std::function_ref<bool(const Delta&)> emit,
                                     std::function_ref<bool()> gone) {
  BatchedRun* const run = &r;
  const Outcome& outcome = run->out;
  bool alive = true;
  for (;;) {
    std::deque<Delta> deltas;
    bool done = false;
    {
      std::unique_lock<std::mutex> lock(run->mu);
      run->cv.wait_for(lock, kClientPoll, [&] { return !run->deltas.empty() || run->done; });
      deltas.swap(run->deltas);
      done = run->done;
    }
    for (const Delta& d : deltas) {
      if (alive && !emit(d)) {
        alive = false;
        cancel_batched(*run);
      }
    }
    if (done) break;
    if (alive && gone()) {
      alive = false;
      cancel_batched(*run);
    }
  }
  const Finish& fin = run->fin;
  if (impl_->slot_cache) {
    std::print(stderr, "prefix: slot {:d} kind {} restart {:d} of {:d}\n", fin.slot, run->kind, fin.cached_tokens,
               outcome.prompt_ids.size());
    std::fflush(stderr);
  }
  if (fin.reason == Finish::Error) throw std::runtime_error(fin.error);
  if (!run->error.empty()) throw std::runtime_error(run->error);
  run->out.slot = fin.slot;
  return std::move(run->out);
}

void Server::handle_batched(const httplib::Request& request, httplib::Response& response, const Request& parsed,
                            double t_start) {
  // The submit comes first, as the serial server's acquire(): a full queue is a 503 before any stream starts. A
  // prompt the template or the length check refuses is a 400 - inside the stream for a streaming request, as the
  // serial server reports it.
  const bool messages = parsed.messages_api;
  const Deadline deadline{opts_.request_timeout_s > 0 ? t_start + opts_.request_timeout_s : 0};
  std::shared_ptr<BatchedRun> run;
  std::string refused;
  try {
    run = submit_batched(parsed, [&] { return stopping() || request.is_connection_closed() || deadline.passed(); });
  } catch (const QueueFull& error) {
    refuse_full(response, messages, opts_.queue_full_429, error.what());
    return;
  } catch (const Busy& error) {
    refuse(response, messages, 503, error.what(), "server_overloaded");
    return;
  } catch (const BadRequest& error) {
    if (!parsed.stream) {
      refuse(response, messages, 400, error.what(), "invalid_request_error");
      return;
    }
    refused = error.what();
  } catch (const ClientGone& error) {   // gone while its images were encoded
    if (deadline.passed() && !stopping()) return late_reply(response, parsed, t_start);
    meter_failed(parsed, t_start, true, error.what());
    refuse_failed(response, messages, error);
    return;
  } catch (const std::exception& error) {   // the tower failed (a device fault)
    meter_failed(parsed, t_start, false, error.what());
    refuse_failed(response, messages, error);
    return;
  }
  if (!parsed.stream) {
    try {
      Outcome outcome = wait_batched(*run, [](const Delta&) { return true; }, [&] {
        return stopping() || request.is_connection_closed() || deadline.passed();
      });
      if (outcome.cancelled && deadline.passed() && !stopping()) outcome.finish_reason = "timeout";
      meter(parsed, t_start, outcome);
      log_request(parsed, request.body, t_start, outcome);
      remember_turn(parsed, outcome);
      record_session(outcome);
      const std::unique_ptr<Reply> reply = make_reply(parsed);
      log_guard(reply->id, outcome);
      response.set_content(reply->body(outcome, t_start), "application/json");
    } catch (const std::exception& error) {
      meter_failed(parsed, t_start, false, error.what());
      refuse_failed(response, messages, error);
    }
    return;
  }
  response.set_header("Cache-Control", "no-cache");
  response.set_header("X-Accel-Buffering", "no");
  response.set_chunked_content_provider(
      "text/event-stream",
      [this, parsed, run, refused, messages, body = request.body, t_start, deadline,
       closed = request.is_connection_closed](size_t, httplib::DataSink& sink) mutable {
        const std::unique_ptr<Reply> reply = make_reply(parsed);
        double t_written = steady_seconds();
        const auto write = [&sink, &t_written](const std::string& frame) {
          if (frame.empty()) return true;
          t_written = steady_seconds();
          return sink.write(frame.data(), frame.size());
        };
        bool role_sent = false;
        const auto send_role = [&] {
          if (role_sent) return true;
          role_sent = true;
          return write(reply->start());
        };
        if (!run) {
          (void)write(error_frame(messages, refused, "invalid_request_error"));
        } else {
          try {
            Outcome outcome = wait_batched(*run, [&](const Delta& d) {
              bool ok = true;
              if (!d.text.empty() || d.kind == Delta::Call) ok = send_role();
              return write(reply->delta(d)) && ok;
            }, [&] {
              // the Messages API's ping while the request waits or its prompt pass runs (polled every kClientPoll)
              if (messages && !role_sent && steady_seconds() - t_written > kPingSeconds)
                (void)write(MessagesStream::ping());
              return stopping() || closed() || deadline.passed();
            });
            if (outcome.cancelled && deadline.passed() && !stopping()) outcome.finish_reason = "timeout";
            meter(parsed, t_start, outcome);
            (void)send_role();
            (void)write(reply->end(outcome, t_start));
            log_guard(reply->id, outcome);
            log_request(parsed, body, t_start, outcome);
            remember_turn(parsed, outcome);
            record_session(outcome);
          } catch (const std::exception& error) {
            meter_failed(parsed, t_start, false, error.what());
            (void)write(failed_frame(messages, error));
          }
        }
        (void)write(stream_tail(messages));
        sink.done();
        return true;
      },
      // A client that left before the stream began never reaches the provider: its request is cancelled here
      // (a no-op once it finished).
      [this, run](bool) {
        if (run) cancel_batched(*run);
      });
}

void Server::late_reply(httplib::Response& response, const Request& parsed, double t_start) {
  meter_failed(parsed, t_start, true, "the request timed out before it started");
  if (!parsed.stream) {
    Outcome late;
    late.finish_reason = "timeout";
    response.set_content(make_reply(parsed)->body(late, t_start), "application/json");
    return;
  }
  response.set_header("Cache-Control", "no-cache");
  response.set_header("X-Accel-Buffering", "no");
  response.set_chunked_content_provider("text/event-stream", [this, parsed, t_start](size_t, httplib::DataSink& sink) {
    const std::unique_ptr<Reply> reply = make_reply(parsed);
    Outcome late;
    late.finish_reason = "timeout";
    const std::string frames = reply->start() + reply->end(late, t_start) + stream_tail(parsed.messages_api);
    sink.write(frames.data(), frames.size());
    sink.done();
    return true;
  });
}

}  // namespace server
