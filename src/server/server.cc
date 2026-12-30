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

#include "common/card_fault.h"
#include "common/host_memory.h"
#include "model/routes.h"
#include "mqb/media_tower/units.h"
#include "server/anthropic.h"
#include "server/api_key.h"
#include "mqb/chat/loop_guard.h"
#include "mqb/chat/opener.h"
#include "server/json_struct.h"
#include "server/metrics.h"
#include "server/export_digest.h"
#include "mqb/scheduler/mqb_scheduler.h"
#include "server/reasoning_memory.h"
#include "server/sha256.h"
#include "server/thinking_sign.h"
#include "server/trace.h"
#include "mqb/media_tower/image/decode.h"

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
const mqb::mnemosyne::DiskConfig* disk_of(const Options& o) {
  return o.prefix_disk.dir.empty() || o.prefix_cache_bytes == 0 ? nullptr : &o.prefix_disk;
}

// The prefix cache `make` builds over `disk`. After a reset or reconfigure (`fall_back`) a disk tier that cannot start
// again (its directory removed or made unwritable meanwhile) leaves the cache in RAM alone rather than the server with
// none; `off` gets why, for the log and the route's answer. At startup the error stands, as b70-serve's refusal.
template <class Make>
auto over_disk(const mqb::mnemosyne::DiskConfig* disk, bool fall_back, std::string& off, const Make& make) {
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

// The request's API key name for the log, the metrics and the trace: "-" for --api-key's unnamed key, "" for none.
std::string key_name(const Request& r) { return r.key ? r.key->name() : ""; }

// The request was cancelled (its client hung up, or the server is stopping) before its prefill: nothing ran, nobody
// reads the reply.
struct ClientGone : std::runtime_error {
  using std::runtime_error::runtime_error;
};

bool has_image_parts(const Request& r);
void refuse_failed(httplib::Response& response, bool messages, const std::exception& error);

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
  impl_->svr.Post(".*", loading);   // a model's own routes are known once it is loaded
  impl_->svr.Get(kModelsRoute, loading);
  impl_->svr.Get(kModelRoute, loading);
  impl_->svr.Get(kStatusRoute, loading);
  for (const char* route : {kHealthRoute, kReadyRoute})
    impl_->svr.Get(route, [](const httplib::Request&, httplib::Response& response) {
      response.status = 503;
      response.set_content(R"({"status":"loading"})", "application/json");
    });
  version_route(impl_->svr);
  require_api_key(impl_->svr, opts.api_keys);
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

// A format whose markers are read by their ids (Format::markers): the ids, and where its calls are messages the headers
// that open no call and the fixed part of a request's header rules.
struct Server::MarkIds {
  std::vector<std::pair<uint32_t, const Marker*>> marks;
  SeenIds::CallMessages messages;
  HeaderRules rules;   // role, message, ends; a request copies it and adds its own headers and flags
  // The text the parser, the guard and the opener read for one generated id: a marker's code for a marker id, the id's
  // text otherwise - a marker spelled out in text is text.
  std::string read(uint32_t id, std::string piece) const {
    std::erase(piece, Marker::kLead);
    for (const auto& [mark, marker] : marks) {
      if (mark != id) continue;
      if (piece.ends_with(marker->text)) piece.erase(piece.size() - marker->text.size());
      return piece + std::string(marker->code);
    }
    return piece;
  }
};

struct Server::Impl {
  httplib::Server svr;
  std::unique_ptr<ReasoningMemory> memory;
  std::set<uint32_t> eos;
  mutable std::mutex state_mutex;
  std::condition_variable queue_changed;
  size_t imaging = 0;   // the requests reading their images (ImagePlace)
  std::atomic<size_t> route_files = 0;   // Options::route_files_most's count
  int port = 0;
  std::thread thread;
  std::atomic<uint64_t> next_id{0};
  uint64_t id_seed = std::random_device{}() * 0x100000000ull + std::random_device{}();   // the Messages API's msg_ ids
  std::atomic<uint64_t> next_log{0};
  uint64_t created = unix_time();
  // the model's copies: every request runs on the scheduler over their places, one or several.
  mqb::serve::Places* places = nullptr;
  uint32_t max_len() const {   // the longest a request may grow to on any copy
    uint32_t n = 0;
    for (uint32_t c = 0; c < places->copies(); ++c) n = std::max(n, places->copy(c).max_len());
    return n;
  }
  // The requests' prompts are rendered and encoded on their own threads, beside each other: the template renderer
  // keeps no state and the tokenizer is called from several threads (TokIface). marks_mutex: the ids read once from
  // the tokenizer on first use, below. grammar_mutex: structured output's token table and grammars.
  std::mutex marks_mutex, grammar_mutex;
  // The requests reach the scheduler in the order they arrived, whichever prompt is encoded first: a request takes
  // its number when it is counted in (arrive), waits for the numbers before it to have left before it is submitted
  // (wait), and leaves when it is submitted or has failed.
  struct Arrivals {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t next = 0, turn = 0;
    std::set<uint64_t> left;   // numbers past `turn` that have left
    uint64_t arrive() {
      const std::lock_guard<std::mutex> lock(mu);
      return next++;
    }
    void wait(uint64_t n) {
      std::unique_lock<std::mutex> lock(mu);
      cv.wait(lock, [&] { return turn == n; });
    }
    void leave(uint64_t n) {
      {
        const std::lock_guard<std::mutex> lock(mu);
        left.insert(n);
        while (left.erase(turn) != 0) ++turn;
      }
      cv.notify_all();
    }
  } arrivals;
  struct Arrived {   // a request's number among the arrivals, given back when it is submitted or fails
    Arrivals* all = nullptr;
    uint64_t number = 0;
    ~Arrived() {
      if (all != nullptr) all->leave(number);
    }
  };
  std::unique_ptr<mqb::mnemosyne::PrefixSlots> slot_cache;
  std::unique_ptr<mqb::scheduler::MQBScheduler> sched;
  // The control routes' turn (state_mutex, queue_changed): the requests submitted and
  // not yet gone (each BatchedRun's), and a turn held - a request arriving then waits before its submit.
  size_t runs = 0;
  bool turn = false;
  // The prefix cache's size at startup: what its pinned host memory holds, the most a reconfigure may ask.
  size_t prefix_bytes_started = 0;
  size_t disk_cap_started = 0;   // the disk tier's cap at startup (0: started without one)
  std::string disk_off;          // why the last reset or reconfigure left the disk tier off ("": it was not)
  // GuardTags::close_text tokenised (under marks_mutex, on first use).
  std::string guard_close_text;
  std::vector<uint32_t> guard_close;
  std::optional<SystemEnd> system_end;   // the chat format's (under marks_mutex, on first use)
  // The tool-call block's open and close marker ids (GuardSection::Call), tokenised once (under marks_mutex) on the
  // first request with an exempt server-side penalty; nullopt: either marker is not one id.
  bool call_marks_read = false;
  std::optional<std::pair<uint32_t, uint32_t>> call_marks;
  // The format's marker ids (MarkIds), read once (under marks_mutex; nullopt: a marker is not one id).
  bool mark_ids_read = false;
  std::optional<MarkIds> mark_ids;
  // Structured output (under grammar_mutex): every id's bytes and markers, read once, and the output grammars by their
  // spec (mqb/chat/structured_output.h output_grammar_key), at most kGrammars of them kept.
  std::shared_ptr<const grammar::TokenTable> tokens;
  std::map<std::string, std::shared_ptr<const grammar::Grammar>> grammars;
  static constexpr size_t kGrammars = 64;
  // stop() sets it first: every request's cancel signal (beside its own client's hang-up) from then on.
  std::atomic<bool> stopping{false};
  // note_failed / note_done: the failures in a row a full card explains.
  std::mutex full_mutex;
  uint32_t full_fails = 0;
  uint64_t full_refused = 0;   // common::refused_count() at the last one
  double full_at = 0;          // when the last one failed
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

Server::Server(Deps deps, Options opts, mqb::serve::Places& places)
    : deps_(deps), opts_(std::move(opts)), impl_(std::make_unique<Impl>()) {
  if (const std::string why = otlp_refusal(opts_.metrics, opts_.otlp_traces_endpoint); !why.empty())
    throw std::invalid_argument(why);
  const char* memory = std::getenv("B70_REASONING_MEMORY");
  if (memory && std::string_view(memory) == "1" && opts_.chat_format && opts_.chat_format->facts.reasoning_ids && !opts_.recompute_answers)
    impl_->memory = std::make_unique<ReasoningMemory>();
  impl_->eos.insert(opts_.eos_ids.begin(), opts_.eos_ids.end());
  impl_->places = &places;
  if (opts_.recompute_answers) opts_.parallel_desc += ", deterministic";
  if (!opts_.fingerprint_setup.empty()) {
    opts_.fingerprint_setup["parallel-desc"] = opts_.parallel_desc;
    impl_->started_setup = opts_.fingerprint_setup;
    impl_->fingerprint = system_fingerprint(opts_.fingerprint_setup);
  }
  if (opts_.chat_format) {
    impl_->signer =
        std::make_unique<ThinkingSigner>(opts_.thinking_dir, ThinkingSigner::kCapBytes, opts_.thinking_key_file);
    if (!impl_->signer->warning().empty()) std::print(stderr, "warning: {}\n", impl_->signer->warning());
  }
  impl_->model_fingerprint =
      opts_.fingerprint_setup.contains("export") ? opts_.fingerprint_setup.at("export") : opts_.served_model;
  if (opts_.sampling_defaults)
    std::print(stderr, "{}\n",
               loop_default_line(opts_.presence, opts_.override_presence, opts_.sampling_defaults->presence_penalty));
  if (opts_.session_lookup) {
    const auto& lookup = *opts_.session_lookup;
    const auto& recorder = opts_.session_recorder;
    const std::string target = recorder
        ? std::format("recording to {} ({:d} sessions, {:.1f} MB)", recorder->dir(), recorder->sessions(),
                      recorder->recording_bytes() / 1e6)
        : lookup.dir();
    std::print(stderr, "session lookup: {}; {}{}\n", target, lookup.description(),
               opts_.copies ? "" :
               "; the current configuration has no lookup drafter");
    opts_.session_lookup->start();
  }
  impl_->prefix_bytes_started = opts_.prefix_cache_bytes;
  if (disk_of(opts_)) impl_->disk_cap_started = opts_.prefix_disk.cap_bytes;
  start_scheduler(false);
  impl_->svr.set_tcp_nodelay(opts_.tcp_nodelay);
  // what no route caught (a request waiting for its turn when a card is lost): httplib's own reply has no body
  impl_->svr.set_exception_handler([](const httplib::Request& request, httplib::Response& response, std::exception_ptr e) {
    try {
      std::rethrow_exception(e);
    } catch (const std::exception& error) {
      refuse_failed(response, request.path.starts_with(kMessagesRoute), error);
    } catch (...) {
      refuse_failed(response, request.path.starts_with(kMessagesRoute), std::runtime_error("unknown error"));
    }
  });
  require_api_key(impl_->svr, opts_.api_keys);
  // With images a request body holds them as base64: 64 screenshots of 1,920 x 1,080 as PNG are up to 8.3 MB each
  // (6.2 MB of pixels that do not compress), 530 MB together - past httplib's 100 MB.
  if (sees()) impl_->svr.set_payload_max_length(size_t(640) << 20);
  if (opts_.chat_format) {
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
    impl_->svr.Post(kTokenizeRoute, [this](const httplib::Request& request, httplib::Response& response) {
      you_make_me_wanna_meow(request, response);   // /tokenize
    });
    impl_->svr.Post(kDetokenizeRoute, [this](const httplib::Request& request, httplib::Response& response) {
      you_make_me_wanna_hiss(request, response);   // /detokenize
    });
  }
  if (opts_.routes != nullptr) add_model_routes();
  impl_->svr.Get(kModelsRoute, [this](const httplib::Request&, httplib::Response& response) {
    const uint32_t max_len = impl_->max_len();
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
    const uint32_t max_len = impl_->max_len();
    response.set_content(model_body(opts_.served_model, impl_->created, max_len), "application/json");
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
      if (!impl_->turn) {   // a control route's turn may be swapping the scheduler; requests wait for it, none refused
        waiting = impl_->sched->waiting();
        full = impl_->sched->full();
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
  // pages now, those free, those borrowed from the expert cache and the most they may grow to
  impl_->svr.Get(kStatusRoute, [this](const httplib::Request&, httplib::Response& response) {
    nlohmann::json j{{"running", 0}, {"waiting", 0}};
    mqb::scheduler::PoolStatus pool;
    {
      std::lock_guard<std::mutex> lock(impl_->state_mutex);
      if (!impl_->turn) {   // a control route's turn may be swapping the scheduler
        j["running"] = impl_->sched->active();
        j["waiting"] = impl_->sched->waiting();
        pool = impl_->sched->pool_status();
      }
    }
    j["kv_pool"] = {{"pages", pool.pages}, {"free", pool.free}, {"borrowed", pool.borrowed},
                    {"ceiling", pool.ceiling}, {"page_positions", pool.page_positions}};
    if (!opts_.started.empty()) j["start"] = nlohmann::json::parse(opts_.started);
    response.set_content(j.dump(), "application/json");
  });
  if (opts_.metrics) {
    impl_->metrics = std::make_unique<Metrics>(opts_.served_model,
                                               impl_->max_len(),
                                               opts_.parallel_desc, opts_.api_keys && opts_.api_keys->named());
    if (opts_.routes != nullptr) impl_->metrics->routes_counted_as(opts_.routes->counted_as());
    if (!opts_.otlp_traces_endpoint.empty())
      impl_->tracer = std::make_unique<Tracer>(opts_.otlp_traces_endpoint, opts_.otlp_queue_spans);
    impl_->svr.Get(kMetricsRoute, [this](const httplib::Request&, httplib::Response& response) {
      Metrics::State state;
      {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        // a control route's turn may be swapping the scheduler: no request runs then
        if (!impl_->turn) {
          state.running = double(impl_->sched->active());
          state.waiting = double(impl_->sched->waiting());
          state.kv_usage = impl_->sched->kv_usage();
        }
      }
      std::optional<uint64_t> dropped;
      if (impl_->tracer) dropped = impl_->tracer->dropped();
      response.set_content(impl_->metrics->text(state, dropped), "text/plain; version=0.0.4; charset=utf-8");
    });
  }
}

void Server::start_scheduler(bool restart) {
  mqb::serve::Places& places = *impl_->places;
  mqb::scheduler::SchedulerOptions so;
  so.queue_depth = opts_.queue_depth;
  so.eos_ids = opts_.eos_ids;
  so.kv_usage = opts_.metrics;
  so.pool_status = true;   // GET /v1/status
  so.media_held = restart && opts_.media != nullptr;
  if (opts_.prefix_cache_bytes != 0) {
    if (opts_.prefix_alloc == nullptr) throw std::invalid_argument("Server: a prefix cache budget needs an allocator");
    impl_->slot_cache = over_disk(disk_of(opts_), restart, impl_->disk_off, [&](const mqb::mnemosyne::DiskConfig* disk) {
      return std::make_unique<mqb::mnemosyne::PrefixSlots>(places, opts_.prefix_cache_bytes, *opts_.prefix_alloc, disk,
                                           opts_.recompute_answers);
    });
  }
  impl_->sched = std::make_unique<mqb::scheduler::MQBScheduler>(places, so, impl_->slot_cache.get());
  impl_->sched->start();
}

// After a control route, the turn held: the copies as loaded, and the scheduler over opts_.
void Server::restart_scheduler() {
  impl_->sched->stop();
  impl_->sched.reset();
  impl_->slot_cache.reset();   // its entries back to the pinned host memory
  for (uint32_t c = 0; c < impl_->places->copies(); ++c) impl_->places->copy(c).reset_to_load();
  start_scheduler(true);
}

bool Server::batch_turn(bool if_idle) {
  std::unique_lock<std::mutex> lock(impl_->state_mutex);
  if (if_idle && (impl_->turn || impl_->runs != 0)) return false;
  impl_->queue_changed.wait(lock, [this] { return !impl_->turn || common::card_faulted(); });
  common::throw_if_faulted();
  impl_->turn = true;
  impl_->queue_changed.wait(lock, [this] { return impl_->runs == 0 || common::card_faulted(); });
  common::throw_if_faulted();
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
    std::string ctx = std::to_string(impl_->places->copy(0).max_len());   // each copy's where they differ
    bool differ = false;
    for (uint32_t c = 1; c < impl_->places->copies(); ++c)
      differ = differ || impl_->places->copy(c).max_len() != impl_->places->copy(0).max_len();
    for (uint32_t c = 1; differ && c < impl_->places->copies(); ++c)
      ctx += " / " + std::to_string(impl_->places->copy(c).max_len());
    ctx += " ids";
    std::string prefix = opts_.prefix_cache_bytes
                             ? std::to_string(opts_.prefix_cache_bytes >> 30) + " GiB of system RAM"
                             : std::string("off");
    if (disk_of(opts_))
      prefix += std::format(" + {:.0f} GB on disk ({})", opts_.prefix_disk.cap_bytes / 1e9, opts_.prefix_disk.dir);
    std::print(stderr, "b70-serve: ready on http://{}:{:d} - model {}{}{}; speculative decoding {}; context {};"
                       " prefix cache {}\n",
               opts_.host.c_str(), impl_->port, opts_.served_model.c_str(),
               opts_.parallel_desc.empty() ? "" : "; parallel ", opts_.parallel_desc.c_str(), opts_.spec.c_str(),
               ctx.c_str(), prefix.c_str());
    if (opts_.routes != nullptr) {
      std::string paths;
      for (const model::RouteInfo& r : opts_.routes->routes()) paths += (paths.empty() ? "" : ", ") + std::string(r.path);
      std::print(stderr, "b70-serve: the model's own routes: {}{}\n", paths,
                 opts_.chat_format ? "" : " (it serves no chat routes, drafts nothing and keeps no prefix cache)");
    }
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

void Server::fault() {
  { std::lock_guard<std::mutex> lock(impl_->state_mutex); }   // a waiter is either before its check or in its wait
  impl_->queue_changed.notify_all();
  stop();
}

void Server::note_failed(const Request& r, double t_start) {
  constexpr uint32_t kFull = 3;
  if (has_image_parts(r)) return;   // the tower's memory grows with the image: that request's own failure
  {
    std::lock_guard<std::mutex> lock(impl_->full_mutex);
    const uint64_t refused = common::refused_count();
    if (refused == impl_->full_refused || t_start < impl_->full_at) return;
    impl_->full_refused = refused;
    impl_->full_at = steady_seconds();
    if (++impl_->full_fails < kFull) return;
  }
  common::begin_card_fault("a card stays out of memory: " + std::to_string(kFull) + " requests in a row failed and none "
                           "ran in between. Stop what else holds the card's memory or lower --max-len, then start the "
                           "server again");
}

void Server::note_done() {
  std::lock_guard<std::mutex> lock(impl_->full_mutex);
  impl_->full_fails = 0;
}

bool Server::stopping() const { return impl_->stopping.load(std::memory_order_relaxed); }

int Server::bound_port() const {
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  return impl_->port;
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

// A place among the requests reading their images: as many as the queue holds requests (the slots
// and --queue-depth more). Taken before a request's first image is decoded and given back once its
// images are encoded; a request that finds none is refused (Busy) before any image work.
struct Server::ImagePlace {
  explicit ImagePlace(Server& s) : impl(*s.impl_) {
    const size_t places = impl.places->slots() + s.opts_.queue_depth;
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

std::shared_ptr<void> Server::count_run(mqb::scheduler::MQBScheduler*& sched) {
  {
    std::unique_lock<std::mutex> lock(impl_->state_mutex);
    impl_->queue_changed.wait(lock, [this] { return !impl_->turn || common::card_faulted(); });
    common::throw_if_faulted();
    ++impl_->runs;
    sched = impl_->sched.get();
  }
  return std::shared_ptr<void>(nullptr, [impl = impl_.get()](void*) {
    {
      std::lock_guard<std::mutex> lock(impl->state_mutex);
      --impl->runs;
    }
    impl->queue_changed.notify_all();
  });
}

namespace {
// The request as its chat format reads it.
Ask ask_of(const Request& r) {
  return {.messages = r.messages, .tools = r.tools, .kwargs = r.template_kwargs, .reasoning_effort = r.reasoning_effort,
          .enable_thinking = r.enable_thinking, .calls = r.tool_choice != Request::ToolChoice::None,
          .structured = &r.structured, .reasoning_ids = &r.reasoning_ids};
}
}  // namespace

std::string Server::render_prompt(const Request& r, std::vector<PromptPiece>& pieces, std::vector<std::string>& images) {
  std::string prompt;
  pieces.clear();
  images.clear();
  const bool has_images = has_image_parts(r);
  if (has_images && !sees())
    throw BadRequest("image parts are refused: this server loads no vision tower (start b70-serve with --vision on)");
  try {
    if (!r.chat) {
      prompt = r.prompt;
    } else {
      Prompt written = opts_.chat_format->prompt(ask_of(r), deps_.tmpl);
      prompt = std::move(written.text);
      pieces = std::move(written.pieces);
      images = std::move(written.images);
    }
    // a chat template writes one pad an image part, every message's parts in order (a format that writes its pads itself
    // returned its own above)
    if (has_images && images.empty())
      for (const nlohmann::ordered_json& m : r.messages)
        if (const nlohmann::ordered_json& c = m.at("content"); c.is_array())
          for (const nlohmann::ordered_json& p : c)
            if (p.is_object() && p.contains("type") && p.at("type") == "image_url")
              images.push_back(p.at("image_url").at("url").get<std::string>());
  } catch (const std::exception& error) {
    throw BadRequest(error.what());
  }
  return prompt;
}

std::vector<uint32_t> Server::probe_images(const std::vector<uint32_t>& ids, std::vector<std::string> urls,
                                           uint32_t max_len, std::vector<Picture>& pictures) {
  using mqb::media_tower::Kind;
  pictures.clear();
  if (urls.empty()) return ids;
  const size_t n = urls.size();
  if (n > opts_.image_limit)
    throw BadRequest(std::to_string(n) + " images in one request; this server takes at most " +
                     std::to_string(opts_.image_limit) + " (--limit-mm-per-prompt)");
  const mqb::media_tower::Info& info = *opts_.media->info(Kind::Image);
  const uint64_t wrap_extra = (info.layout.wrap.first != 0 ? 1 : 0) + (info.layout.wrap.second != 0 ? 1 : 0);
  uint64_t len = ids.size();   // the prompt with every image's pad expanded
  uint64_t pixels = 0;
  std::vector<mqb::media_tower::Probed> files;
  for (size_t k = 0; k < n; ++k) {
    try {
      Picture p{.bytes = mqb::media_tower::image::decode_data_url(std::exchange(urls[k], {})), .probed = {}};
      p.probed = opts_.media->probe(p.file());
      files.push_back(p.probed);
      pictures.push_back(std::move(p));
    } catch (const std::invalid_argument& error) {
      throw image_refusal(k, n, error.what());
    } catch (const std::bad_alloc&) {
      throw no_image_memory(k, n);
    }
    len += uint64_t(files.back().grid.rows()) + wrap_extra - 1;
    pixels += files.back().size;
  }
  if (pixels > info.request_most)
    throw BadRequest("the request's " + std::to_string(n) + " images hold " + std::to_string(pixels / 1'000'000) +
                     " MP; one request takes at most " + std::to_string(info.request_most / 1'000'000) +
                     " MP: send fewer or smaller images");
  if (len + 1 > max_len)
    throw BadRequest("prompt is " + std::to_string(len) + " tokens with its " + std::to_string(n) +
                     " images; max_model_len is " + std::to_string(max_len));
  const size_t pads = size_t(std::ranges::count(ids, info.layout.pad));
  if (pads < n)   // the template left image parts out: of a role it writes no images for
    throw BadRequest("the chat template wrote " + std::to_string(pads) + " of the request's " + std::to_string(n) +
                     " image parts: it writes no image in a message of some role "
                     "(an image in a system, assistant or tool message); send the images in user messages");
  try {
    return mqb::media_tower::place_ids(ids, files, opts_.media->layouts());
  } catch (const std::invalid_argument& error) {   // the text holds the image token itself
    throw BadRequest(std::string(error.what()) + ": the image token is written by image parts only");
  }
}

mqb::media_tower::Placed Server::with_images(std::vector<uint32_t> ids, std::span<const Picture> pictures,
                                       std::function_ref<bool()> gone, Outcome::Images& times) {
  if (pictures.empty()) {
    mqb::media_tower::Placed text;
    text.ids = std::move(ids);
    return text;
  }
  times.t_start = steady_seconds();
  const size_t n = pictures.size();
  std::vector<mqb::media_tower::Rows> encoded;
  double decode_s = 0;
  for (size_t k = 0; k < n; ++k) {
    const auto left = [&](const char* where) {
      common::throw_if_faulted();
      return ClientGone(std::string("the request was cancelled (the client hung up or the server is stopping) ") + where +
                        " its image " + std::to_string(k + 1) + " of " + std::to_string(n));
    };
    if (decode_s > opts_.image_decode_s)
      throw image_refusal(k, n,
                          std::format("the request's images before it took {:.1f} s to decode, over the limit of {:g} "
                                      "s: send fewer or smaller images", decode_s, opts_.image_decode_s));
    if (gone()) throw left("before");
    try {
      encoded.push_back(opts_.media->encode(pictures[k].file(), pictures[k].probed, gone));
    } catch (const mqb::media_tower::Cancelled&) {
      throw left("in");
    } catch (const mqb::media_tower::Failed& error) {   // the tower's run, not the image
      common::throw_if_faulted();
      throw Busy("image " + std::to_string(k + 1) + " of " + std::to_string(n) + ": " + error.what());
    } catch (const std::invalid_argument& error) {
      throw image_refusal(k, n, error.what());
    } catch (const std::bad_alloc&) {
      throw no_image_memory(k, n);
    }
    decode_s += encoded.back().prepare_s;
    times.tower_s += encoded.back().tower_s;
    times.encoded += encoded.back().prepare_s > 0;
  }
  times.t_end = steady_seconds();
  times.decode_s = decode_s;
  times.count = uint32_t(n);
  // the pads were checked against the images with their headers (probe_images)
  mqb::media_tower::Placed p = mqb::media_tower::place(ids, encoded, opts_.media->layouts());
  std::print(stderr, "images: {:d} ({:d} tokens) in {:.1f} ms\n", n, p.ids.size() - ids.size() + n,
             1e3 * (times.t_end - times.t_start));
  return p;
}

bool Server::may_call(const Request& r) {
  return r.chat && r.tools.is_array() && !r.tools.empty() && r.tool_choice != Request::ToolChoice::None;
}

int64_t Server::reasoning_budget(const Request& r) const {
  // the prompt could not say that no reasoning is wanted: one the model still opens is closed at once
  if (r.chat && opts_.chat_format->closes_reasoning(ask_of(r))) return 0;
  return r.reasoning_budget.value_or(opts_.reasoning_budget);
}

std::unique_ptr<LoopGuard> Server::make_guard(const Request& r, const std::string& prompt) const {
  if (!r.chat) return nullptr;
  const int64_t budget = reasoning_budget(r);
  // A request with ignore_eos is a fixed-length run (the repo's benches): the model may legitimately write new turns, so
  // no loop check - its explicit budget still holds.
  const bool detect = opts_.loop_guard && !r.ignore_eos;
  if (!detect && budget < 0) return nullptr;
  GuardTags tags = opts_.chat_format->guard_tags(prompt, may_call(r));
  // required: no close of the server's opens the answer, which would end the turn without a call
  if (r.tool_choice == Request::ToolChoice::Required) tags.close_again.clear();
  return std::make_unique<LoopGuard>(std::move(tags), detect, budget);
}

uint32_t Server::system_ids(const Request& r, const std::string& prompt, const std::vector<uint32_t>& ids) {
  if (!r.chat || !SystemEnd::opens(*opts_.chat_format, prompt)) return 0;
  std::lock_guard<std::mutex> lock(impl_->marks_mutex);
  if (!impl_->system_end) impl_->system_end.emplace(*opts_.chat_format, deps_.tok);
  return (*impl_->system_end)(ids);
}

const std::vector<uint32_t>& Server::guard_close_ids(const std::string& close_text) {
  std::lock_guard<std::mutex> lock(impl_->marks_mutex);
  if (impl_->guard_close_text != close_text || impl_->guard_close.empty()) {
    impl_->guard_close = deps_.tok.encode(close_text);
    impl_->guard_close_text = close_text;
  }
  return impl_->guard_close;
}

const Server::MarkIds* Server::mark_ids() {
  std::lock_guard<std::mutex> lock(impl_->marks_mutex);
  if (!impl_->mark_ids_read) {
    impl_->mark_ids_read = true;
    const Format& format = *opts_.chat_format;
    MarkIds m;
    bool one = true;
    for (const Marker& marker : format.markers()) {
      const std::vector<uint32_t> ids = deps_.tok.encode(marker.text);
      one = one && ids.size() == 1;
      m.marks.emplace_back(ids.empty() ? 0u : ids[0], &marker);
    }
    if (format.facts.message_calls) {
      m.messages = format.call_messages(deps_.tok);
      m.rules = format.header_rules(deps_.tok, opts_.eos_ids);
    }
    if (one) {
      std::print(stderr, "{}: message markers read by id\n", format.facts.name);
      impl_->mark_ids = std::move(m);
    } else {
      std::print(stderr, "{}: a message marker is not one token of this tokenizer: markers are read in the text and "
                         "no header rule applies\n", format.facts.name);
    }
    std::fflush(stderr);
  }
  return impl_->mark_ids ? &*impl_->mark_ids : nullptr;
}

namespace {
// How a request's ids are chosen, for its line in the log: its sampling after the server's defaults, what changes nothing
// left out, its stop strings and its tools.
std::string sampling_text(const Request& r, const Sampling& s) {
  std::string t = "greedy";
  if (!s.greedy) {
    t = std::format("temperature {:g}, top_k {:d}, top_p {:g}", s.temperature, s.top_k, s.top_p);
    if (s.min_p > 0.0f) t += std::format(", min_p {:g}", s.min_p);
  }
  if (s.repetition_penalty != 1.0f) t += std::format(", repetition_penalty {:g}", s.repetition_penalty);
  if (s.presence_penalty != 0.0f) t += std::format(", presence_penalty {:g}", s.presence_penalty);
  if (s.frequency_penalty != 0.0f) t += std::format(", frequency_penalty {:g}", s.frequency_penalty);
  if (!r.stop.empty()) t += std::format(", {:d} stop string{}", r.stop.size(), r.stop.size() == 1 ? "" : "s");
  if (r.tools.is_array() && !r.tools.empty()) t += std::format(", {:d} tool{}", r.tools.size(), r.tools.size() == 1 ? "" : "s");
  return t;
}

}  // namespace

Sampling Server::request_sampling(const Request& r, const std::string& prompt, SeenIds& seen) {
  if (!opts_.chat_format) return with_loop_default(r, default_presence_penalty(opts_.presence, false), opts_.override_presence);
  const Format& format = *opts_.chat_format;
  const GuardTags tags = format.guard_tags(prompt, false);
  Sampling s = with_loop_default(r, default_presence_penalty(opts_.presence, tags.starts_thinking), opts_.override_presence);
  if (format.facts.message_calls) {
    // where the output stands among its messages is read for every chat request: the penalties' exemption and the
    // header rules (HeaderRules) both go by it
    if (const MarkIds* ids = r.chat ? mark_ids() : nullptr)
      seen.exempt_call_messages(&ids->messages, format.in_header(prompt));
    else
      s.presence_exempt = s.frequency_exempt = false;
    return s;
  }
  if (s.presence_exempt || s.frequency_exempt) {
    std::lock_guard<std::mutex> lock(impl_->marks_mutex);
    if (!impl_->call_marks_read) {
      impl_->call_marks_read = true;
      for (const GuardSection& section : tags.sections) {
        if (section.kind != GuardSection::Call) continue;
        const std::vector<uint32_t> open = deps_.tok.encode(spelled(format.markers(), section.open)),
                                    close = deps_.tok.encode(spelled(format.markers(), section.close));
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
  if (outcome.open_calls != 0)
    std::print(stderr, "tool calls: request {} ended inside its thinking on {:d} complete call{}: returned as tool calls\n",
               id, outcome.open_calls, outcome.open_calls == 1 ? "" : "s");
  if (!outcome.guard_notes.empty() || outcome.open_calls != 0) std::fflush(stderr);
}

// One request's text rules: each id's text through the streamer and the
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
  // A Messages API request (Request::messages_api): the reply's blocks in the order they are emitted (Outcome::blocks),
  // and for every run of reasoning the generated ids it is signed over - the first run's from the output's start, a
  // later run's from the id that brought its first text, each up to the first output after it - copied when the run
  // ends and handed out with the next delta emitted (Delta::reasoning_ids).
  bool keep_reasoning_ids = false;
  bool reasoning_open = false;
  std::vector<uint32_t> reasoning_ids;
  std::vector<size_t> text_ends;   // ... and, per generated id, out.raw_text's size after it
  // tool_choice required or a named tool: the call written where the answer starts (null: neither). `banned`: the
  // ids the request's sampler masks (Sampling::banned points here).
  std::unique_ptr<ToolOpener> opener;
  std::vector<uint32_t> banned;
  // A format whose markers are read by id: they, and their ids (null: the tokenizer has not one id for each, they are read
  // in the text). A format whose calls are messages: the request's header rules where it may call a tool (`ruled`: its
  // sampling reads them). After the first close the server writes, no reasoning message is opened again.
  std::span<const Marker> markers;
  const MarkIds* marks = nullptr;
  HeaderRules rules;
  bool ruled = false;
  // The guard's closes written so far, and the text of the one the server writes now (GuardTags::close_text, then
  // close_again).
  uint32_t closes = 0;
  const std::string& next_close() {
    const GuardTags& tags = guard->tags();
    if (closes++ == 0 && ruled) rules.no_self = true;
    return closes > 1 && !tags.close_again.empty() ? tags.close_again : tags.close_text;
  }
  // The text the server writes itself, as the opener reads it.
  std::string written(const std::string& text) const { return markers.empty() ? text : coded(markers, text); }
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
    size_t cut = pending.size() - (final ? 0 : std::min(hold, pending.size()));
    while (cut > 0 && cut < pending.size() && (static_cast<uint8_t>(pending[cut]) & 0xC0) == 0x80) --cut;   // whole characters
    if (cut == 0) return;
    Delta d;
    d.kind = Delta::Content;
    d.text = pending.substr(0, cut);
    d.reasoning_ids = std::exchange(reasoning_ids, {});
    out.text += d.text;
    out.parsed.content += d.text;
    pending.erase(0, d.text.size());
    send(d);
  }
  // A delta to the client; a Messages API request's reply keeps it as a block, or as more text of the last one.
  void send(const Delta& d) {
    if (keep_reasoning_ids) {
      if (d.kind == Delta::Call || out.blocks.empty() || out.blocks.back().kind != d.kind) {
        Outcome::Block block;
        block.kind = d.kind;
        // (the first block's reasoning is signed from the output's first id, as a reply with one thinking block is)
        if (d.kind == Delta::Reasoning && !out.blocks.empty() && !out.out_ids.empty())
          block.from = out.out_ids.size() - 1;
        out.blocks.push_back(std::move(block));
      }
      if (d.kind == Delta::Call) out.blocks.back().call = d.call;
      else out.blocks.back().text += d.text;
    }
    emit(d);
  }
  void route(const std::vector<Delta>& deltas) {
    for (const Delta& d : deltas) {
      if (d.kind == Delta::Reasoning) {
        reasoning_open = keep_reasoning_ids;
      } else if (reasoning_open) {
        reasoning_open = false;
        size_t n = out.out_ids.size();
        // a call the open reasoning ended in: the reasoning's ids are those before the first such call's marker
        if (d.open_bytes != 0)
          n = size_t(std::ranges::upper_bound(text_ends, out.raw_text.size() - d.open_bytes) - text_ends.begin());
        // the run's block is the last one: reasoning is sent as it comes, and nothing was sent after it
        Outcome::Block& block = out.blocks.back();
        block.to = std::max(n, block.from);
        reasoning_ids.assign(out.out_ids.begin() + block.from, out.out_ids.begin() + block.to);
      }
      if (d.open_bytes != 0) ++out.open_calls;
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
        send(call);
        continue;
      }
      send(d);
    }
  }
  // `read`: the text as the parser reads it (a marker read by its id as its code), the id's own text otherwise.
  void add_text(const std::string& text, const std::string& read) {
    out.raw_text += text;
    if (parser) route(parser->push(read));
    else pending += text;
  }
  void add_text(const std::string& text) { add_text(text, text); }
  // One generated id (already in out.out_ids): its text, then the stop strings. True when one ended the request.
  // `forced`: an id the server wrote (the close of the reasoning, a tool_choice call), which the guard reads for its
  // markers only; the opener was given the text of the server's ids before they were written.
  bool push_id(uint32_t id, bool is_eos, bool forced = false) {
    verdict = GuardVerdict{};
    if (!is_eos) {
      const std::string piece = streamer->push(id);
      const std::string read = marks ? marks->read(id, piece) : written(piece);
      add_text(piece, read);
      if (opener && !forced) opener->push(read);
      if (guard) {
        if (forced) guard->push_forced(id, read);
        else verdict = guard->push(id, read);
      }
    }
    if (keep_reasoning_ids) text_ends.push_back(out.raw_text.size());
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
    if (parser && (eos_stop || out.finish_reason == "length")) route(parser->finish(eos_stop));
    flush_pending(true);
    if (eos_stop && !out.parsed.tool_calls.empty()) out.finish_reason = "tool_calls";
  }
};

std::unique_ptr<grammar::Constraint> Server::make_constraint(const Request& r, const std::string& prompt) {
  if (!r.structured.any()) return nullptr;
  OutputSpec spec;
  spec.out = r.structured;
  std::lock_guard<std::mutex> lock(impl_->grammar_mutex);
  if (r.chat) {
    const Format& format = *opts_.chat_format;
    spec.format = &format;
    spec.tools = r.tools;
    spec.calls_allowed = r.tools.is_array() && !r.tools.empty() && r.tool_choice != Request::ToolChoice::None;
    spec.call_required = r.tool_choice == Request::ToolChoice::Required || r.tool_choice == Request::ToolChoice::Named;
    spec.starts_thinking = format.guard_tags(prompt, false).starts_thinking;
    spec.in_answer = format.in_answer(prompt);
    for (const std::string& marker : format.reply_markers())
      if (const std::vector<uint32_t> ids = deps_.tok.encode(marker); ids.size() == 1) spec.markers[marker] = ids[0];
  } else {
    spec.out.strict_tools.clear();
  }
  spec.eos = opts_.eos_ids;
  const std::string key = output_grammar_key(spec);
  std::shared_ptr<const grammar::Grammar> g;
  if (const auto it = impl_->grammars.find(key); it != impl_->grammars.end()) g = it->second;
  if (!g) {
    try {
      g = output_grammar(spec);
    } catch (const SchemaError& e) {
      throw BadRequest(e.what());
    }
    if (!g) return nullptr;   // nothing of the reply is constrained
    // too many: the oldest by key order is as good as any, drop all but this
    if (impl_->grammars.size() >= Impl::kGrammars) impl_->grammars.clear();
    impl_->grammars[key] = g;
  }
  if (!impl_->tokens) {
    impl_->tokens = deps_.tok.token_table();
    if (!impl_->tokens) {   // each id's text, the format's markers and the EOS ids marked
      const uint32_t n = deps_.tok.vocab_used();
      std::vector<std::string> bytes(n);
      std::vector<uint8_t> marker(n, 0);
      for (uint32_t id = 0; id < n; ++id) bytes[id] = deps_.tok.decode({id});
      for (const auto& [text, id] : spec.markers)
        if (id < n) marker[id] = 1;
      for (const uint32_t id : opts_.eos_ids)
        if (id < n) marker[id] = 1;
      impl_->tokens = grammar::TokenTable::make(std::move(bytes), std::move(marker));
    }
  }
  return std::make_unique<grammar::Constraint>(g, impl_->tokens);
}

void Server::tool_choice_setup(const Request& r, const std::string& prompt, TextRouter& text, Sampling& s,
                               const SeenIds& seen) {
  using C = Request::ToolChoice;
  if (!r.chat) return;
  const Format& format = *opts_.chat_format;
  const bool messages = format.facts.message_calls;
  C choice = r.tool_choice;
  std::string name = r.tool_choice_name;
  text.markers = format.markers();
  if (!text.markers.empty()) text.marks = mark_ids();
  if (messages) {
    // required with one tool to call is that tool named: the server writes its header
    if (choice == C::Required && r.tools.is_array() && r.tools.size() == 1) {
      const nlohmann::ordered_json& tool = r.tools[0];
      const nlohmann::ordered_json& fn = tool.is_object() && tool.contains("function") ? tool.at("function") : tool;
      if (fn.is_object() && fn.contains("name") && fn.at("name").is_string()) {
        choice = C::Named;
        name = fn.at("name").get<std::string>();
      }
    }
  }
  // Calls that are messages, in a request that may make one: its header rules (HeaderRules). No reasoning message with a reasoning
  // budget of 0 (thinking off) and after a close the server writes; under required no end of the turn before a call.
  // A greedy request takes its ids on the host for them, so it gets them only where one can apply: a sampled one
  // reads whole rows anyway.
  const int64_t budget = messages && may_call(r) ? reasoning_budget(r) : -1;
  if (messages && may_call(r) && text.marks && seen.reads_messages()) {
    text.rules = text.marks->rules;
    format.request_rules(deps_.tok, text.rules, r.tools, /*no_self=*/budget == 0, /*call_first=*/choice == C::Required);
    if (!s.greedy || budget >= 0 || text.rules.call_first) {
      s.rule(text.rules, seen);
      text.ruled = true;
    }
  }
  if (choice == C::Auto) return;
  // none: no call at all. A call that closes the thinking it stands in is none either: the server then writes the required
  // one.
  if (choice == C::None || !format.facts.open_calls) text.parser->set_open_calls(false);
  // Calls that are messages have no marker of one id: under none a message to a tool is read as content.
  if (choice == C::None && messages) text.parser->set_parse_calls(false);
  if (choice == C::None) {
    for (const std::string& marker : format.call_markers())
      if (const std::vector<uint32_t> ids = deps_.tok.encode(marker); ids.size() == 1) text.banned.push_back(ids[0]);
  } else if (choice == C::Named || !messages) {
    text.opener = std::make_unique<ToolOpener>(format, prompt, name, budget != 0);
  }
  if (choice != C::None && (!text.opener || text.opener->banned().empty())) return;
  s.ban(text.banned);
}

std::vector<uint32_t> Server::tool_open_ids(TextRouter& text) {
  const std::string call = text.opener->take();
  for (const std::string& marker : text.opener->banned())
    if (const std::vector<uint32_t> ids = deps_.tok.encode(marker); ids.size() == 1) text.banned.push_back(ids[0]);
  return deps_.tok.encode(call);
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

// "drafts: 212 steps, 40 of them without drafts; DFlash 2: 150 steps (31 trees), 812/1104 drafts kept (0.736), steps by
// depth 1:10 3:20 7:120; its own text: ..."
std::string drafts_line(uint32_t steps, std::span<const mqb::scheduler::DraftCounts> drafts) {
  uint32_t with = 0;
  std::string sources;
  for (const mqb::scheduler::DraftCounts& d : drafts) {
    with += d.steps;
    sources += std::format("; {}: {:d} steps ({:d} trees), {:d}/{:d} drafts kept ({:.3f}), steps by depth",
                           d.source.empty() ? "its own text" : d.source, d.steps, d.trees, d.kept, d.drafts,
                           double(d.kept) / double(d.drafts));
    for (size_t i = 0; i < d.depths.size(); ++i)
      if (d.depths[i] != 0) sources += std::format(" {:d}:{:d}", i, d.depths[i]);
  }
  return std::format("drafts: {:d} steps, {:d} of them without drafts{}", steps, steps - with, sources);
}

}  // namespace

void Server::log_request(const Request& r, const std::string& body, double t_start,
                         const Outcome& outcome) {
  if (!outcome.cancelled) note_done();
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
    const size_t capacity = impl_->places->of(uint32_t(std::max(outcome.slot, 0))).max_len();
    std::string lookup_stats;
    if (opts_.session_lookup) {
      const auto& c = outcome.session_lookup;
      lookup_stats = std::format("; session lookup: {:d} entries, {:d} drafts, {:d} accepted",
                                 c.entries, c.drafted, c.accepted);
    }
    // the key's tokens_per_minute counts the request's ids once it ends
    if (r.key) r.key->spend(outcome.usage.prompt_tokens + outcome.usage.completion_tokens, t_end);
    std::print(stderr,
               "request: prompt {:d} ids ({:d} cached, {:d} read), first token after {:.2f} s = {:.0f} t/s read;"
               " {:d} ids generated in {:.2f} s = {:.1f} t/s; context {:d} of {:d} ({:.0f} %){}{}{}{}\n",
               prompt, cached, prompt - cached, first_s, read_tps, out, decode_s, gen_tps, used, capacity,
               capacity ? 100.0 * double(used) / double(capacity) : 0.0,
               outcome.slot >= 0 ? (std::string(", slot ") + std::to_string(outcome.slot)).c_str() : "",
               lookup_stats, r.key ? "; key=" + r.key->name() : "",
               outcome.sampling.empty() ? "" : "; " + outcome.sampling);
    if (!outcome.drafts.empty()) std::print(stderr, "{}\n", drafts_line(outcome.steps, outcome.drafts));
    if (outcome.slot >= 0 && outcome.t_begun > 0 && outcome.t_first_token > 0) {   // the stages to the first id
      const auto ms = [](double a, double b) { return 1e3 * (b - a); };
      const mqb::mnemosyne::PrefixReport& p = outcome.prefix;
      std::print(stderr,
                 "request: to the first id {:.1f} ms - parse {:.1f}, template {:.1f}, tokenize {:.1f}, queue {:.1f},"
                 " prefix lookup {:.1f}, restore {:.1f}, prefill {:.1f}, between its prefill calls {:.1f}, first id {:.1f}\n",
                 ms(t_start, t_first), ms(t_start, outcome.t_generate), ms(outcome.t_generate, outcome.t_rendered),
                 ms(outcome.t_rendered, outcome.t_encoded), ms(outcome.t_encoded, outcome.t_granted), p.plan_ms,
                 p.restore_ms, p.prefill_ms,
                 ms(outcome.t_granted, outcome.t_begun) - p.plan_ms - p.restore_ms - p.prefill_ms,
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
  if (r.key) record["key"] = r.key->name();
  if (outcome.slot >= 0) record["slot"] = outcome.slot;
  if (outcome.slot >= 0 && impl_->places->copies() > 1) record["copy"] = impl_->places->copy_of(uint32_t(outcome.slot));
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
  // it left the queue: the scheduler's grant (never granted: it waited to its end)
  q.scheduled = outcome.t_granted != 0 ? outcome.t_granted : q.finished;
  q.prefix_cache = opts_.prefix_cache_bytes != 0;
  q.key = key_name(r);
  m->finished(q);
  if (impl_->tracer) trace(r, q, &outcome, nullptr);
}

void Server::meter_failed(const Request& r, double t_start, bool gone, const char* error) {
  if (!gone) note_failed(r, t_start);
  if (!impl_->metrics) return;
  impl_->metrics->failed(gone ? "abort" : "error", key_name(r));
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
  const std::string operation = !r.route.empty() ? r.route : r.chat ? "chat" : "text_completion";
  // the OpenTelemetry GenAI conventions' names; b70.* for the engine's own
  nlohmann::json attrs = nlohmann::json::array({str_attr("gen_ai.operation.name", operation),
                                                str_attr("gen_ai.request.model", model),
                                                str_attr("gen_ai.response.model", opts_.served_model),
                                                str_attr("b70.mode", mode_of(opts_.parallel_desc))});
  if (r.key) attrs.push_back(str_attr("b70.api_key", r.key->name()));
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
                                        operation + " " + model, 2, ns(q.arrived),
                                        ns(q.finished), std::move(attrs), error ? 2 : 0, error ? error : ""));
  impl_->tracer->push(std::move(spans));
}

std::vector<uint32_t> Server::prompt_ids(const Request& parsed) {
  const uint32_t max_len = impl_->max_len();
  std::vector<uint32_t> ids;
  std::vector<std::string> images;
  {
    std::vector<PromptPiece> pieces;
    const std::string prompt = render_prompt(parsed, pieces, images);
    ids = pieces.empty() ? deps_.tok.encode(prompt) : deps_.tok.encode_pieces(pieces, /*reuse=*/false);
  }
  // each image's tokens from its header: nothing is decoded, no tower runs
  std::vector<Picture> pictures;
  return probe_images(ids, std::move(images), max_len, pictures);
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
    const Request parsed = parse_request(request.body, body.contains("messages"), Sampling{},
                                         opts_.chat_format->facts.developer_role);
    const uint32_t max_len = impl_->max_len();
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
    if (json_nests_past(request.body)) throw BadRequest(body_too_deep());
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
  return snapshot_export_digest(snapshot);
}

std::string system_fingerprint(const std::map<std::string, std::string>& setup) {
  std::string bytes;
  for (const auto& [key, value] : setup) bytes += key + "=" + value + "\n";
  return std::string("b70-") + B70_VERSION + "-" + hex(sha256(bytes.data(), bytes.size()), 8);
}

// The settings of the server's own options (Reconfigure's comment): applied to opts_ or refused into `done`, and taken
// out of `settings`. Values as on the command line: a string or a non-negative integer.
void Server::own_settings(nlohmann::json& settings, Reconfigured& done) {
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
}

// POST /v1/control/reconfigure: the request takes its turn in the queue (the requests before it finish, those after it
// wait), the settings are applied, the server's speculative state is derived again and the prefix cache emptied - as
// a server started with the new settings would begin - and one line on the log says what changed. Every slot also goes
// back to the state the load left (the engine's reset_to_load) and the scheduler starts again over the new settings.
void Server::reconfigure(const httplib::Request& request, httplib::Response& response) {
  const auto refuse = [&response](int status, const std::string& message, const char* type) {
    response.status = status;
    response.set_content(error_body(message, type), "application/json");
  };
  if (!is_loopback(request.remote_addr))
    return refuse(403, "reconfigure answers clients on this machine only (a loopback address)", "permission_error");
  if (json_nests_past(request.body)) return refuse(400, body_too_deep(), "invalid_request_error");
  nlohmann::json body = nlohmann::json::parse(request.body, nullptr, /*allow_exceptions=*/false);
  if (!body.is_object())
    return refuse(400, "request body must be a JSON object of settings named as the flags, e.g. {\"spec\": \"off\"}",
                  "invalid_request_error");
  if (!opts_.reconfigure)
    return refuse(409, "this server switches no setting in place; restart it with the new flags", "invalid_request_error");
  (void)batch_turn(/*if_idle=*/false);
  try {
    Reconfigured own;
    own_settings(body, own);
    Reconfigured done = opts_.reconfigure(body, opts_);
    done.applied.insert(done.applied.end(), own.applied.begin(), own.applied.end());
    done.refused.insert(done.refused.end(), own.refused.begin(), own.refused.end());
    if (!done.applied.empty()) {
      restart_scheduler();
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
      const char* after = opts_.prefix_cache_bytes ? " (every slot as loaded, the prefix cache empty)"
                                                   : " (every slot as loaded)";
      std::print(stderr, "b70-serve: reconfigured in place: {}{}\n", what, after);
      std::fflush(stderr);
    }
    nlohmann::json answer = json_struct::write(done);
    if (!done.applied.empty() && !impl_->disk_off.empty()) answer["warning"] = impl_->disk_off;
    response.set_content(answer.dump(), "application/json");
  } catch (const std::exception& error) {
    refuse(500, error.what(), "server_error");
  }
  end_turn();
}

// POST /v1/control/reset: the server as just loaded - the engine's reset_to_load (every slot's sequence, its load
// plan), the prefix cache emptied, prompt lookup's history and the drafter's calibration cleared -
// so a timed run starts cold without a reload. Refused while a request runs or waits (it would lose its state).
void Server::reset_to_load(const httplib::Request& request, httplib::Response& response) {
  const auto refuse = [&response](int status, const std::string& message, const char* type) {
    response.status = status;
    response.set_content(error_body(message, type), "application/json");
  };
  if (!is_loopback(request.remote_addr))
    return refuse(403, "reset answers clients on this machine only (a loopback address)", "permission_error");
  const char* running = "a request is running; reset once it has finished";
  if (!batch_turn(/*if_idle=*/true)) return refuse(409, running, "invalid_request_error");
  try {
    const bool disk = disk_of(opts_) != nullptr;
    if (disk && impl_->slot_cache) impl_->slot_cache->cache().forget_disk();
    restart_scheduler();
    std::print(stderr, "b70-serve: reset to the loaded state (the prefix cache starts empty{})\n",
               disk ? ", its disk copies deleted" : "");
    std::fflush(stderr);
    nlohmann::json answer = {{"status", "reset"}};
    if (!impl_->disk_off.empty()) answer["warning"] = impl_->disk_off;
    response.set_content(answer.dump(), "application/json");
  } catch (const std::exception& error) {
    refuse(500, error.what(), "server_error");
  }
  end_turn();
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
  // the ids a reasoning block is signed over: its own, up to the first output after it or else the output's end
  static std::vector<uint32_t> reasoning_ids(const Outcome& o, const Outcome::Block& b) {
    const size_t to = std::min(b.to, o.out_ids.size()), from = std::min(b.from, to);
    return std::vector<uint32_t>(o.out_ids.begin() + from, o.out_ids.begin() + to);
  }
  std::string body(const Outcome& outcome, double) override {
    std::vector<ReplyBlock> blocks;
    for (const Outcome::Block& b : outcome.blocks) {
      ReplyBlock block{b.kind, b.text, {}, b.call};
      if (b.kind == Delta::Reasoning && !b.text.empty())
        block.signature = owner.sign_thinking(reasoning_ids(outcome, b), b.text);
      blocks.push_back(std::move(block));
    }
    return message_body(id, r.model, blocks, r.thinking_omitted,
                        stop_reason(outcome.finish_reason, outcome.stop_sequence), outcome.usage);
  }
  std::string start() override { return stream.start(); }
  std::string delta(const Delta& d) override { return stream.delta(d); }
  std::string end(const Outcome& outcome, double) override {
    // a thinking block the stream still holds open is the reply's last block
    const bool open = !outcome.blocks.empty() && outcome.blocks.back().kind == Delta::Reasoning;
    return stream.end(stop_reason(outcome.finish_reason, outcome.stop_sequence), outcome.usage,
                      open ? reasoning_ids(outcome, outcome.blocks.back()) : std::vector<uint32_t>());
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
// An API key's limit refuses with the 429 too, `retry_after` the seconds its limit names.
void refuse_full(httplib::Response& response, bool messages, bool limited, const std::string& message,
                 uint32_t retry_after = 1) {
  if (!limited) return refuse(response, messages, 503, message, "server_overloaded");
  response.set_header("Retry-After", std::to_string(retry_after));
  refuse(response, messages, 429, message, "rate_limit_exceeded");
}
std::string error_frame(bool messages, const std::string& message, const std::string& type) {
  return messages ? MessagesStream::error(400, message) : "data: " + error_body(message, type) + "\n\n";
}
// A request that failed once it was taken in (its reason goes to the log): a 400 where what it asks is at fault, a 503
// where the server has no room for it now, else a 500.
std::pair<int, const char*> failed_as(const std::exception& error) {
  std::print(stderr, "request: failed: {}\n", error.what());
  std::fflush(stderr);
  if (dynamic_cast<const BadRequest*>(&error)) return {400, "invalid_request_error"};
  if (dynamic_cast<const Busy*>(&error)) return {503, "server_overloaded"};
  return {500, "server_error"};
}
void refuse_failed(httplib::Response& response, bool messages, const std::exception& error) {
  const auto [status, type] = failed_as(error);
  refuse(response, messages, status, error.what(), type);
}
std::string failed_frame(bool messages, const std::exception& error) {
  const auto [status, type] = failed_as(error);
  return messages ? MessagesStream::error(status, error.what()) : "data: " + error_body(error.what(), type) + "\n\n";
}
// The stream's last frame: OpenAI's [DONE]; the Messages API ends with message_stop (or its error event).
std::string stream_tail(bool messages) { return messages ? "" : kDone; }

// How long a Messages API stream may stay silent in a long prompt pass before a ping keeps it alive.
constexpr double kPingSeconds = 10;

}  // namespace

std::string Server::sign_thinking(const std::vector<uint32_t>& out_ids, const std::string& text) {
  // the ids before the model's close of its reasoning (all of them when it never closed it)
  const std::vector<uint32_t> close = deps_.tok.encode(reasoning_close(*opts_.chat_format));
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
    // a prompt in pieces takes the exact ids; the formats that render one text take the stored text
    if (r.kind == ThinkingSigner::Restored::FromIds && opts_.chat_format->facts.reasoning_ids)
      kept.ids = std::move(r.ids);
    return kept;
  }, /*turn_order=*/opts_.chat_format->facts.turn_order);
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

bool Server::admit(const httplib::Request& request, httplib::Response& response, bool messages, double t_start,
                   std::shared_ptr<KeyUse>& key) {
  if (!opts_.api_keys) return true;
  bool sent = false;
  const std::shared_ptr<const ApiKey> matched = opts_.api_keys->match(request, messages, sent);
  if (!matched) {   // the file changed in between
    refuse_api_key(response, messages, sent);
    return false;
  }
  std::string why;
  uint32_t retry_after = 1;
  key = ApiKeys::admit(matched, t_start, why, retry_after);
  if (!key) refuse_full(response, messages, true, why, retry_after);
  return key != nullptr;
}

void Server::remember_turn(const Request& r, const Outcome& outcome) {
  if (!impl_->memory || !r.chat || r.messages_api || outcome.cancelled) return;
  if (outcome.finish_reason != "stop" && outcome.finish_reason != "tool_calls") return;
  std::vector<uint32_t> ids;
  if (!outcome.blocks.empty() && outcome.blocks.front().kind == Delta::Reasoning &&
      std::ranges::count(outcome.blocks, Delta::Reasoning, &Outcome::Block::kind) == 1)
    ids = MessagesReply::reasoning_ids(outcome, outcome.blocks.front());
  impl_->memory->remember(r.messages, outcome.parsed.content, outcome.parsed.tool_calls, outcome.parsed.reasoning, ids,
                          r.tools, r.key ? r.key->name() : "");
}

void Server::handle(const httplib::Request& request, httplib::Response& response, Route route) {
  const double t_start = steady_seconds();
  const bool messages = route == Route::Messages;
  Request parsed;
  try {
    parsed = messages ? parse_messages_request(request.body)
                      : parse_request(request.body, route == Route::Chat, opts_.sampling_defaults.value_or(Sampling{}),
                                      /*developer_role=*/opts_.chat_format->facts.developer_role);
  } catch (const BadRequest& error) {
    refuse(response, messages, 400, error.what(), "invalid_request_error");
    return;
  }
  if (!admit(request, response, messages, t_start, parsed.key)) return;
  if (impl_->memory && route == Route::Chat)
    impl_->memory->restore(parsed.messages, parsed.reasoning_ids, parsed.tools, parsed.key ? parsed.key->name() : "");
  if (impl_->tracer) parsed.traceparent = request.get_header_value("traceparent");
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    parsed.system_fingerprint = impl_->fingerprint;
  }
  handle_batched(request, response, parsed, t_start);
}

// ---- a request on the scheduler -------------------------------------------------------------------------------
//
// One request under mqb::scheduler::MQBScheduler. The scheduler's tick thread runs the per-id rules for it in
// on_token / on_done (the streamer, the stop strings, the tool-call parser, the repetition penalty's seen ids)
// and queues the deltas; the request's own HTTP thread waits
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
    mqb::scheduler::Finish fin;
    SeenIds seen;
    std::unique_ptr<TextRouter> text;
    bool stopped = false;   // a stop string (or the loop guard) ended it
    uint32_t forced_left = 0;   // the close of the reasoning the scheduler is feeding: its ids still to come back
    std::string error;      // the end-of-request text rules threw (on_done): the request fails with it
    // --metrics: the last step that returned its ids (the inter-token latency); a speculative engine's steps come through
    // on_step, a plain one's are its ids
    double t_step = 0;
    bool stepped = false;
    // The scheduler's Job holds the callbacks, which hold this run: a weak reference back, no cycle.
    std::weak_ptr<mqb::scheduler::Job> job;
    // One of Impl::runs from the submit until the run is gone (the scheduler and the HTTP thread both done with it).
    std::shared_ptr<void> counted;
};

std::shared_ptr<Server::BatchedRun> Server::submit_batched(const Request& r, std::function_ref<bool()> gone) {
  using Run = BatchedRun;
  std::shared_ptr<mqb::speculation::SessionLookup::Request> store_request;
  if (opts_.session_lookup)
    store_request = std::make_shared<mqb::speculation::SessionLookup::Request>(opts_.session_lookup.get());
  auto run = std::make_shared<Run>();
  Outcome& outcome = run->out;
  // A control route's turn: wait for it, then count the run (the route resets the scheduler only with none counted)
  // and read the scheduler under the same lock - before anything uses it. A text request does so on receipt and
  // counts as incoming while its prompt is rendered (an idle pass engine holds a request submitted meanwhile for this
  // one); an image request once its images are encoded, so neither a control route nor the pass engine waits on its
  // decodes and tower runs.
  mqb::scheduler::MQBScheduler* sched = nullptr;
  Impl::Arrived arrived;
  const auto enter = [&] {
    run->counted = count_run(sched);
    arrived.number = impl_->arrivals.arrive();
    arrived.all = &impl_->arrivals;
  };
  struct Incoming {
    mqb::scheduler::MQBScheduler* s = nullptr;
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
  outcome.t_generate = steady_seconds();
  {   // on this request's thread, beside the other requests' prompts
    std::vector<PromptPiece> pieces;
    prompt = render_prompt(r, pieces, images);
    outcome.t_rendered = steady_seconds();
    ids = pieces.empty() ? deps_.tok.encode_prompt(prompt) : deps_.tok.encode_pieces(pieces, /*reuse=*/true);
  }
  outcome.t_encoded = steady_seconds();
  // each image's header is read here: nothing is decoded, no tower runs
  const uint32_t max_len = impl_->max_len();
  std::vector<Picture> pictures;
  (void)probe_images(ids, std::move(images), max_len, pictures);
  // An image request decodes and encodes its images before it takes a place in the queue, holding one of the image
  // places instead: text requests keep the queue's places while images are read.
  std::optional<ImagePlace> image_place;
  if (!pictures.empty()) image_place.emplace(*this);
  mqb::media_tower::Placed placed = with_images(std::move(ids), pictures, gone, outcome.images);
  pictures.clear();
  image_place.reset();
  if (with_parts) enter();
  outcome.prompt_ids = std::move(placed.ids);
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
      r.chat ? output_parser(*opts_.chat_format, prompt, r.tools) : nullptr, r.stop,
      [rp = run.get()](const Delta& d) {
        std::lock_guard<std::mutex> lock(rp->mu);
        rp->deltas.push_back(d);   // the HTTP thread is woken by on_ready
      });
  run->text->guard = make_guard(r, prompt);
  run->text->keep_reasoning_ids = r.messages_api || (impl_->memory && r.chat);

  mqb::scheduler::SchedRequest sr;
  sr.prompt = outcome.prompt_ids;
  sr.keys = std::move(placed.keys);
  if (!placed.files.empty()) sr.media = std::make_shared<const mqb::media_tower::Placed>(std::move(placed));
  sr.max_tokens = r.max_tokens.value_or(UINT32_MAX);
  sr.min_tokens = r.min_tokens;
  sr.ignore_eos = r.ignore_eos;
  sr.split_last = r.chat && opts_.prefix_split_last;
  if (impl_->slot_cache) sr.system = system_ids(r, prompt, outcome.prompt_ids);
  sr.sampling = request_sampling(r, prompt, run->seen);
  run->out.sampling = sampling_text(r, sr.sampling);
  if (store_request) sr.session_store = store_request->store();
  const bool penalised = sr.sampling.penalised();
  if (penalised) {
    for (uint32_t id : outcome.prompt_ids) run->seen.add(id);
    sr.sampling.penalise(run->seen);
  }
  run->text->grammar = make_constraint(r, prompt);
  if (run->text->grammar) sr.sampling.constrain(*run->text->grammar);
  tool_choice_setup(r, prompt, *run->text, sr.sampling, run->seen);
  const bool counted = penalised || sr.sampling.header_rules;
  const std::shared_ptr<Run> rp = run;   // the callbacks keep the run alive until the scheduler drops them
  const std::set<uint32_t>* eos = &impl_->eos;
  Metrics* const metrics = impl_->metrics.get();
  const std::string key = key_name(r);
  sr.on_token = [rp, eos, metrics, key](uint32_t id) {
    Outcome& o = rp->out;
    if (o.out_ids.empty() && o.t_first_token == 0) {
      o.t_first_token = steady_seconds();
      const std::lock_guard<std::mutex> lock(rp->mu);
      rp->deltas.emplace_back();   // the first id is out, whatever text it shows
    }
    if (metrics && rp->forced_left == 0 && (!rp->stepped || rp->t_step == 0)) {   // not the close's replayed ids
      const double now = steady_seconds();
      if (rp->t_step != 0) metrics->inter_token(now - rp->t_step, key);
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
  sr.on_ready = [rp] {
    bool any;
    {
      std::lock_guard<std::mutex> lock(rp->mu);
      any = !rp->deltas.empty();
    }
    if (any) rp->cv.notify_all();
  };
  // the grammar moves on, and the seen ids grow, as the slot consumes each id: a step's rows add the pending id and the
  // drafts to them, so an id sent before the step that consumes it is not among them yet. The server's own ids
  // go in when it writes them (take_forced).
  if (run->text->grammar || counted)
    sr.on_fed = [rp, counted](uint32_t id) {
      if (counted) rp->seen.add_output(id);
      rp->text->consume(id);
    };
  // A speculative iteration's drafts verified and kept, for the loop guard (looping text is accepted almost whole) and
  // --metrics.
  sr.on_step = [rp, metrics, key](uint32_t drafted, uint32_t kept) {
    if (metrics) {
      metrics->spec_step(drafted, kept, key);
      rp->out.spec_step(drafted, kept);
      rp->stepped = true;
      const double now = steady_seconds();
      if (rp->t_step != 0) metrics->inter_token(now - rp->t_step, key);
      rp->t_step = now;
    }
    if (rp->text->guard) rp->text->guard->step(drafted, kept);
  };
  // The reasoning is to end (a loop, or the thinking budget; before the first id with budget 0), or the answer starts
  // under tool_choice required or a named tool: the scheduler asks for the close's ids and the call's after
  // them, feeds them through the slot's decode replay and passes each to on_token.
  const auto close_due = [](const TextRouter& t) {
    return t.guard && (t.verdict.kind == GuardVerdict::EndThinking || t.guard->close_due_at_start());
  };
  sr.force_due = [rp, close_due] {
    const TextRouter& t = *rp->text;
    return close_due(t) || (t.opener && t.opener->due());
  };
  sr.take_forced = [this, rp, close_due, counted](uint32_t room) -> std::vector<uint32_t> {
    TextRouter& t = *rp->text;
    std::vector<uint32_t> ids;
    if (close_due(t)) {
      GuardVerdict why = t.verdict;
      t.verdict = GuardVerdict{};
      if (why.kind != GuardVerdict::EndThinking) {
        why.kind = GuardVerdict::EndThinking;
        why.budget = true;
      }
      const std::string& close_text = t.next_close();
      ids = guard_close_ids(close_text);
      if (ids.empty() || ids.size() > room) {
        t.guard->give_up();
        return {};
      }
      if (t.opener) t.opener->push(t.written(close_text));
      rp->out.guard_notes.push_back(why);
    }
    if (t.opener && t.opener->due()) {
      const std::vector<uint32_t> call = tool_open_ids(t);
      if (ids.size() + call.size() <= room) ids.insert(ids.end(), call.begin(), call.end());
    }
    rp->forced_left = static_cast<uint32_t>(ids.size());
    for (uint32_t id : ids) t.consume(id);   // before the replay draws the id after them
    if (counted)
      for (uint32_t id : ids) rp->seen.add_output(id);
    return ids;
  };
  mqb::mnemosyne::PrefixSlots* const slot_cache = impl_->slot_cache.get();
  sr.on_done = [rp, slot_cache, store_request = std::move(store_request)](const mqb::scheduler::Finish& fin) mutable {
    Outcome& o = rp->out;
    rp->fin = fin;
    o.cancelled = fin.reason == mqb::scheduler::Finish::Cancelled;
    o.t_granted = fin.granted;
    // done is set whatever the text rules below throw - the HTTP thread waits for it.
    try {
      if (slot_cache && fin.slot >= 0) o.prefix = slot_cache->report(uint32_t(fin.slot));
      o.prefix.prefill_ms = fin.prefill_ms;
      o.t_begun = fin.begun;
      if (fin.reason == mqb::scheduler::Finish::Stop || fin.reason == mqb::scheduler::Finish::Length) {
        const bool eos_stop = fin.reason == mqb::scheduler::Finish::Stop && !rp->stopped;
        if (eos_stop) {
          o.finish_reason = "stop";
          if (o.t_first_token == 0) o.t_first_token = steady_seconds();   // the EOS was the first id
        }
        rp->text->finish(eos_stop);
      }
      o.usage.completion_tokens = static_cast<uint32_t>(o.out_ids.size());
      o.usage.cached_tokens = fin.cached_tokens;
      o.session_lookup = fin.session_lookup;
      o.steps = fin.steps;
      o.drafts = fin.drafts;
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

  std::shared_ptr<mqb::scheduler::Job> job;   // the scheduler holds the run's callbacks until on_done
  impl_->arrivals.wait(arrived.number);   // behind the requests that arrived before it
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
  if (std::shared_ptr<mqb::scheduler::Job> job = run.job.lock()) impl_->sched->cancel(job);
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
    common::throw_if_faulted();   // the scheduler has stopped; the run is shared with it and stays valid
    if (alive && gone()) {
      alive = false;
      cancel_batched(*run);
    }
  }
  const mqb::scheduler::Finish& fin = run->fin;
  if (impl_->slot_cache) {
    const mqb::mnemosyne::PrefixReport& p = outcome.prefix;
    std::print(stderr, "prefix: slot {:d} kind {} restart {:d} of {:d} kv_bytes {:d} restore_ms {:.1f} prefill_ms {:.1f}"
                       " store_ms {:.1f}\n", fin.slot, fin.slot >= 0 ? mqb::mnemosyne::plan_kind_name(p.kind) : "none", fin.cached_tokens,
               outcome.prompt_ids.size(), p.kv_bytes, p.restore_ms, p.prefill_ms, p.store_ms);
    std::fflush(stderr);
  }
  if (fin.reason != mqb::scheduler::Finish::Stop && fin.reason != mqb::scheduler::Finish::Length) common::throw_if_faulted();
  if (fin.reason == mqb::scheduler::Finish::Error) {
    if (fin.fault == mqb::scheduler::Finish::Request) throw BadRequest(fin.error);
    if (fin.fault == mqb::scheduler::Finish::Pool) throw Busy(fin.error + ": retry later");
    throw std::runtime_error(fin.error);
  }
  if (!run->error.empty()) throw std::runtime_error(run->error);
  // an answer the server's own stop cuts is no finished one: its client is told, also behind the text it has
  if (outcome.cancelled && stopping())
    throw Busy(std::format("the server is stopping: the answer ends unfinished behind {:d} tokens", outcome.out_ids.size()));
  run->out.slot = fin.slot;
  return std::move(run->out);
}

void Server::handle_batched(const httplib::Request& request, httplib::Response& response, const Request& parsed,
                            double t_start) {
  // The submit comes first: a full queue is a 503 before any stream starts. A
  // prompt the template or the length check refuses is a 400 - inside the stream for a streaming request.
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
      meter_failed(parsed, t_start, stopping(), error.what());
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
              const bool ok = send_role();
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
            meter_failed(parsed, t_start, stopping(), error.what());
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

// ---- the model's own routes -------------------------------------------------------------------------------------
//
// A request is planned on its HTTP thread (model::Routes), its files are encoded there, and its runs go to the
// scheduler as requests that are answered by rows of their prompt (SchedRequest::reads). The thread waits for the
// last of them and has the plan write the body.

// A request's runs with the scheduler. Its callbacks hold it.
struct Server::RoutedRun {
  std::mutex mu;
  std::condition_variable cv;
  size_t left = 0;                       // mu: the runs that have not ended
  std::vector<mqb::prefill::RunRead> reads;       // each its run's, until `left` is 0
  std::vector<mqb::scheduler::Finish> ends;
  std::shared_ptr<void> counted;
};

void Server::add_model_routes() {
  const std::span<const model::RouteInfo> routes = opts_.routes->routes();
  size_t most = sees() ? size_t(640) << 20 : size_t(100) << 20;
  std::string paths;
  for (uint32_t i = 0; i < routes.size(); ++i) {
    most = std::max(most, routes[i].most_body);
    paths += (i != 0 ? ", " : "") + std::string(routes[i].path);
    impl_->svr.Post(std::string(routes[i].path), [this, i](const httplib::Request& request, httplib::Response& response) {
      answer_route(request, response, i);
    });
  }
  impl_->svr.set_payload_max_length(most);
  if (!opts_.chat_format)
    for (const char* const route : {kChatRoute, kCompletionsRoute, kMessagesRoute, kCountTokensRoute, kTokenizeRoute,
                                    kDetokenizeRoute})
      impl_->svr.Post(route, [route, why = std::format("{} answers on routes of its own: {}", opts_.served_model, paths)](
                                 const httplib::Request&, httplib::Response& response) {
        const bool messages = std::string_view(route).starts_with(kMessagesRoute);
        refuse(response, messages, 404, why, "invalid_request_error");
      });
  // behind every handler and refusal, the key check's too
  if (opts_.metrics)
    impl_->svr.set_post_routing_handler([this](const httplib::Request& request, httplib::Response& response) {
      for (const model::RouteInfo& r : opts_.routes->routes())
        if (request.method == "POST" && request.path == r.path) impl_->metrics->route(std::string(r.label), response.status);
    });
}

void Server::answer_route(const httplib::Request& request, httplib::Response& response, uint32_t route) {
  const double t_start = steady_seconds();
  const model::RouteInfo& info = opts_.routes->routes()[route];
  if (info.most_body != 0 && request.body.size() > info.most_body)
    return refuse(response, false, 413, std::format("the body is {:d} bytes; {} takes {:d} at most", request.body.size(),
                                                    info.path, info.most_body), "invalid_request_error");
  Request as;   // what the metrics and the trace know a request by
  as.route = info.label;
  if (!admit(request, response, false, t_start, as.key)) return;
  if (impl_->tracer) as.traceparent = request.get_header_value("traceparent");
  Outcome outcome;
  std::map<std::string, uint64_t> counts;
  const auto gone = [&] { return stopping() || request.is_connection_closed(); };
  try {
    const std::string body = read_routed(route, request.body, gone, outcome, counts);
    if (as.key) as.key->spend(outcome.usage.prompt_tokens, steady_seconds());
    note_done();
    meter(as, t_start, outcome);
    if (impl_->metrics)
      for (const auto& [name, n] : counts) impl_->metrics->counted(name, n);
    response.set_content(body, "application/json");
  } catch (const QueueFull& error) {
    refuse_full(response, false, opts_.queue_full_429, error.what());
  } catch (const Busy& error) {
    response.set_header("Retry-After", "1");
    refuse(response, false, 503, error.what(), "server_overloaded");
  } catch (const BadRequest& error) {
    refuse(response, false, 400, error.what(), "invalid_request_error");
  } catch (const std::exception& error) {
    const bool left = dynamic_cast<const ClientGone*>(&error) != nullptr;
    meter_failed(as, t_start, left, error.what());
    refuse_failed(response, false, error);
  }
}

std::string Server::read_routed(uint32_t route, const std::string& body, std::function_ref<bool()> gone,
                                Outcome& outcome, std::map<std::string, uint64_t>& counts) {
  // ---- the plans: every request of an array is checked before the cards run any
  if (json_nests_past(body)) throw BadRequest(body_too_deep());
  std::vector<std::unique_ptr<model::RoutePlan>> plans;
  const size_t first = body.find_first_not_of(" \t\r\n");
  const bool many = opts_.routes->routes()[route].many && first != std::string::npos && body[first] == '[';
  try {
    if (!many) {
      plans.push_back(opts_.routes->plan(route, body));
    } else {
      const nlohmann::ordered_json all = nlohmann::ordered_json::parse(body);
      for (size_t i = 0; i < all.size(); ++i) {
        try {
          plans.push_back(opts_.routes->plan(route, all[i].dump()));
        } catch (const model::Refused& error) {
          throw model::Refused("request " + std::to_string(i) + ": " + error.what());
        }
      }
    }
  } catch (const model::Refused& error) {
    throw BadRequest(error.what());
  } catch (const nlohmann::json::exception& error) {
    throw BadRequest(std::string("the body is no JSON request: ") + error.what());
  }
  size_t runs = 0, files = 0, held = 0;
  const uint32_t max_len = impl_->max_len();
  for (const auto& plan : plans) {
    runs += plan->runs().size();
    files += plan->files().size();
    for (const mqb::media_tower::File& file : plan->files()) held += file.bytes.size() + file.samples.size_bytes();
    for (const model::RouteRun& run : plan->runs())
      if (run.ids.size() > max_len)
        throw BadRequest(std::format("a run of {:d} tokens; max_model_len is {:d}", run.ids.size(), max_len));
  }

  struct Holding {   // until the request is answered
    std::atomic<size_t>& all;
    size_t mine;
    ~Holding() { all -= mine; }
  } const holding{impl_->route_files, held};
  if (impl_->route_files.fetch_add(held) + held > opts_.route_files_most)
    throw Busy(std::format("server busy: the requests being answered hold up to {:d} MiB of files; retry",
                           opts_.route_files_most >> 20));

  // ---- their files, each encoded once
  std::vector<std::vector<mqb::media_tower::Rows>> rows(plans.size());
  std::vector<double> files_ms(plans.size());
  if (files != 0) {
    if (!opts_.media) throw BadRequest("this model takes no files");
    const ImagePlace place(*this);
    for (size_t p = 0; p < plans.size(); ++p)
      for (const mqb::media_tower::File& file : plans[p]->files()) {
        const std::string which = std::format("file {:d} of {:d}", rows[p].size() + 1, plans[p]->files().size());
        try {
          rows[p].push_back(opts_.media->encode(file, opts_.media->probe(file), gone));
        } catch (const std::invalid_argument& error) {
          throw BadRequest(which + ": " + error.what());
        } catch (const std::bad_alloc&) {
          throw Busy(which + ": the host memory it needs cannot be allocated now: retry later");
        } catch (const mqb::media_tower::Failed& error) {   // the tower's run, not the file
          throw Busy(which + ": " + error.what());
        } catch (const mqb::media_tower::Cancelled& error) {
          throw ClientGone(error.what());
        }
        files_ms[p] += 1e3 * rows[p].back().tower_s;
      }
  }

  // ---- their runs, side by side with every other request's
  const auto run = std::make_shared<RoutedRun>();
  run->left = runs;
  run->reads.resize(runs);
  run->ends.resize(runs);
  mqb::scheduler::MQBScheduler* sched = nullptr;
  std::vector<std::shared_ptr<mqb::scheduler::Job>> jobs;
  const auto cancel = [&] {
    for (const auto& job : jobs) sched->cancel(job);
  };
  if (runs != 0) {
    run->counted = count_run(sched);
    Impl::Arrived arrived{&impl_->arrivals, impl_->arrivals.arrive()};
    impl_->arrivals.wait(arrived.number);   // behind the requests that arrived before it
    for (size_t p = 0; p < plans.size(); ++p)
      for (const model::RouteRun& r : plans[p]->runs()) {
        const size_t k = jobs.size();
        mqb::scheduler::SchedRequest sr;
        sr.prompt = r.ids;
        sr.reads = {.sets = r.sets, .hidden = r.hidden, .head = r.head, .head_ids = r.head_ids, .prefix = r.prefix};
        sr.further = k != 0;
        if (!r.files.empty()) {
          auto placed = std::make_shared<mqb::media_tower::Placed>();
          for (const model::RouteRun::FileAt& f : r.files) placed->files.push_back({f.at, rows[p].at(f.file)});
          sr.media = std::move(placed);
        }
        sr.on_read = [run, k](mqb::prefill::RunRead&& read) { run->reads[k] = std::move(read); };
        sr.on_done = [run, k](const mqb::scheduler::Finish& end) {
          const std::lock_guard<std::mutex> lock(run->mu);
          run->ends[k] = end;
          if (--run->left == 0) run->cv.notify_all();
        };
        try {
          jobs.push_back(sched->submit(std::move(sr)));
        } catch (const std::invalid_argument& error) {
          cancel();
          throw BadRequest(error.what());
        }
        if (!jobs.back()) throw QueueFull("server busy: " + std::to_string(sched->waiting()) + " requests queued");
      }
  }
  for (bool left = false;;) {
    {
      std::unique_lock<std::mutex> lock(run->mu);
      if (run->cv.wait_for(lock, kClientPoll, [&] { return run->left == 0; })) break;
    }
    common::throw_if_faulted();   // the scheduler has stopped; the run is shared with it and stays valid
    if (!left && gone()) {
      left = true;
      cancel();
    }
  }
  outcome.finish_reason = "stop";
  for (const mqb::scheduler::Finish& end : run->ends) {
    if (end.reason == mqb::scheduler::Finish::Cancelled) {
      common::throw_if_faulted();
      throw ClientGone("the request was cancelled");
    }
    if (end.reason == mqb::scheduler::Finish::Error) throw std::runtime_error(end.error);
    outcome.usage.prompt_tokens += end.prompt_tokens;
    outcome.slot = end.slot;
    outcome.t_granted = outcome.t_granted == 0 ? end.granted : std::min(outcome.t_granted, end.granted);
    outcome.t_first_token = std::max(outcome.t_first_token, end.begun);
  }

  // ---- the bodies
  std::string out;
  size_t at = 0;
  for (size_t p = 0; p < plans.size(); ++p) {
    const size_t n = plans[p]->runs().size();
    double read_ms = 0;
    for (size_t k = at; k < at + n; ++k) read_ms = std::max(read_ms, run->ends[k].prefill_ms);
    if (p != 0) out += ",";
    out += plans[p]->answer({.runs = std::span<const mqb::prefill::RunRead>(run->reads).subspan(at, n), .width = opts_.route_width,
                             .model = opts_.served_model, .read_ms = read_ms, .files_ms = files_ms[p]});
    for (const model::RoutePlan::Count& c : plans[p]->counts()) counts[std::string(c.name)] += c.n;
    at += n;
  }
  return many ? "[" + out + "]" : out;
}

}  // namespace server
