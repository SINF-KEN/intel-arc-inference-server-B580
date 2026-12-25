#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "server/adaptive_k.h"
#include "server/chat_format.h"
#include "server/deps.h"
#include "server/grammar.h"
#include "server/images.h"
#include "server/loop_guard.h"
#include "server/metrics.h"
#include "server/openai.h"
#include "server/prefix_cache.h"
#include "server/session_lookup.h"
#include "server/session_record.h"
#include "server/toolcall.h"

namespace httplib {
struct Request;
struct Response;
}  // namespace httplib

namespace server {

// POST /v1/control/reconfigure (docs/17-running-models.md): b70-serve's settings switched on the loaded model. The
// reply lists every key of the request as applied (the flag without "--", the old and the new value) or refused (why).
struct Change {
  std::string setting;
  std::string from;
  std::string to;
};
struct Refusal {
  std::string setting;
  std::string reason;
};
struct Reconfigured {
  std::vector<Change> applied;
  std::vector<Refusal> refused;
};
struct Options;
// Applies `settings` (a JSON object, its keys b70-serve's flags without "--") to the engine and to `opts`' speculative
// fields (spec_lookup .. spec_mtp_lookup, mtp_auto, mtp_adaptive, lookup_adaptive) - nothing else of `opts`. The server
// calls it with no request running and re-derives its speculative state after it. The server switches the keys of its
// own options itself and never passes them: prefix-cache-gb, prefix-cache-disk-gb, and on a server of several requests
// prefill-chunk and spec-fixed-k.
using Reconfigure = std::function<Reconfigured(const nlohmann::json& settings, Options& opts)>;
// The reconfigure route answers loopback clients only: 127.0.0.0/8, ::1 and their IPv4-mapped form.
bool is_loopback(const std::string& address);
// The export's identity for system_fingerprint: a hex sha256 over the snapshot's config.json and its weights index
// (model.safetensors.index.json, else each *.safetensors file's name and size), file names sorted. Empty when the
// directory has no config.json.
std::string export_digest(const std::string& snapshot);
// The responses' system_fingerprint: "b70-<engine version>-" and 16 hex digits of a sha256 over `setup` (every
// "key=value", in key order). The same setup on the same engine version gives the same string after any restart.
std::string system_fingerprint(const std::map<std::string, std::string>& setup);

struct Options {
  std::string host = "0.0.0.0";
  int port = 8000;
  std::string served_model = "b70";
  // the requests that may wait for a turn beyond the ones running (a pair's, with several pairs); one more is refused
  size_t queue_depth = 4;
  // --max-queued-requests N (queue_depth N): a request the full queue refuses gets 429 with Retry-After, OpenAI's
  // error shape or the Messages API's rate_limit_error. false: the 503 server_overloaded (the Messages API's 529).
  bool queue_full_429 = false;
  // --request-timeout S: a request still running S seconds after it arrived (its wait in the queue counted) stops and
  // answers with the output it has, finish_reason "timeout" (the Messages API's stop_reason max_tokens). 0: no limit.
  double request_timeout_s = 0;
  // --api-key / B70_API_KEY (server/api_key.h): a request that sends a key with another value gets 401; one that sends
  // none is served. Empty: nothing checked. Never printed.
  std::string api_key;
  bool tcp_nodelay = true;
  std::vector<uint32_t> eos_ids;
  // the model's chat format (template variables, reasoning tags, tool-call syntax);
  // b70-serve sets it from config.json's model_type. The default is the Qwen path.
  ChatFormat chat_format;
  // what a request that names no temperature / top_p / top_k samples with (parse_request's
  // defaults). b70-serve sets it for every model from its generation_config.json (server::generation_sampling);
  // unset = Sampling{} (greedy unless the request says otherwise).
  std::optional<Sampling> sampling_defaults;
  // Non-empty: write DIR/NNNNNN.json per served request: timings, the
  // request body, prompt and generated ids, the generated text.
  std::string log_requests_dir;
  // --session-record: append each finished request's new token ids to the recording file under the store
  // directory (server::SessionRecord). Null (the default): nothing is recorded.
  std::shared_ptr<SessionRecord> session_recorder;
  std::shared_ptr<SessionLookup> session_lookup;
  // The host prefix cache budget (0 disables snapshots) and its pinned allocator.
  size_t prefix_cache_bytes = 0;
  HostAlloc* prefix_alloc = nullptr;
  // The disk tier behind the prefix cache (prefix_disk.h): every entry also goes to a directory and survives eviction
  // from RAM and a restart. Off (an empty dir) by default; needs prefix_cache_bytes != 0.
  DiskConfig prefix_disk;
  // Opt-in: chat requests feed the last prompt id by a decode replay so that the
  // prompt-end snapshot sits at len - 1 (PrefixSession::begin). Completions never do.
  bool prefix_split_last = false;
  bool discard_generation = false;   // no generated state needed after the final id
  bool reuse_prompt_kv = false;   // full attention, reuse prompt rows on the card, no host snapshots
  // a prefix cache hit never resumes from state decode wrote: a follow-up turn over an earlier answer restores the last
  // prompt-pass snapshot before it and the prompt pass computes the answer again (PrefixSession's recompute_answers)
  bool recompute_answers = false;
  // `--spec mtp`: with an MTP engine (mtp_k() > 0), choose each iteration's K
  // per request (server::AdaptiveK, K <= min(mtp_adaptive.max_k, mtp_k())). Off: every
  // iteration drafts mtp_k(), as before.
  bool mtp_auto = false;
  AdaptiveKOptions mtp_adaptive;
  // external drafts: prompt-lookup speculative decoding. Each iteration's drafts
  // are the continuation of the longest earlier match (>= lookup_min_match ids) of the
  // request's own ids (server::PromptLookup over the prompt and every id kept so far),
  // verified by EngineIface::step_drafts; K per iteration from a per-request
  // server::AdaptiveK over lookup_adaptive (its cost table's drafts free: MtpCost::
  // with_free_drafts). Needs an engine with verify_k() > 0 and mtp_k() == 0 (one proposer
  // per server); the Server constructor refuses anything else. Off: nothing here runs.
  bool spec_lookup = false;
  uint32_t lookup_min_match = 3;
  // Seed each request's matcher with the generated ids of this many earlier requests (each
  // behind a PromptLookup::boundary(), before the prompt): what a client's re-rendered
  // history drops (reasoning) stays matchable. 0: the matcher holds the prompt only and is
  // reused across requests from the common prefix.
  uint32_t lookup_history = 0;
  AdaptiveKOptions lookup_adaptive;
  // prompt lookup inside DFlash. Each iteration first asks
  // server::LookupInDFlash (ENTER >= 8 ids beyond the drafter's window, STAY >= 3 kept) over the request's matcher
  // (indexed as external lookup's, lookup_history 0): its drafts, when it has any, are verified at K up to mtp_k() with
  // the drafter's draft pass skipped; otherwise the iteration is a DFlash one at K from mtp_auto's AdaptiveK (which
  // only DFlash iterations feed). Through EngineIface::step_drafts_or_many; needs an engine with mtp_k() > 0 and
  // dflash_window() > 0, and not spec_lookup - the Server constructor refuses anything else. Off: nothing here runs.
  bool spec_dflash_lookup = false;
  // under `--spec auto` / `mtp`: prompt lookup inside MTP. spec_dflash_lookup's policy
  // with no window (the head attends to the whole context: any earlier source counts) and K up to mtp_k(); without
  // lookup drafts the iteration is an MTP one - the per-step draft choice (server::StepK) for greedy requests where
  // mtp_auto has it, AdaptiveK otherwise, each fed only by its own iterations. Through
  // EngineIface::step_drafts_or_chosen; needs an engine with mtp_lookup(), one engine (not under the scheduler), and
  // neither spec_lookup nor spec_dflash_lookup - the Server constructor refuses anything else.
  bool spec_mtp_lookup = false;
  // How b70-serve runs the model on the cards, for the startup line ("1 card", "pp - ...", "replica - ..."); empty
  // when the family's own runner says it.
  std::string parallel_desc;
  // POST /v1/control/reconfigure's settings (b70-serve sets it where its engine switches some in place); empty: the
  // route answers that this server switches nothing in place.
  Reconfigure reconfigure;
  // --prefill-chunk, a server of several requests only (SchedulerOptions::prefill_rows): the most prompt ids a prefill
  // call gives one request and the rows of a prompt pass, a multiple of 64 up to the engine's planned width; 0 = the
  // engine's own.
  uint32_t prefill_chunk = 0;
  // the vision side (server/images.h) where b70-serve loads the model's vision tower (unless
  // --vision off): a chat request's image parts are encoded and the engine given their rows and positions
  // (EngineIface::set_media). Null: image parts are refused.
  std::shared_ptr<VisionIface> vision;
  // --limit-mm-per-prompt '{"image": N}' (vLLM's flag): the most images a request may hold; a request of more is
  // refused (400) before any of them is read. 64: about the 60 screenshots of 1,920 x 1,080 the vision side keeps
  // features for (an agent re-sends every earlier one each turn, and past that it encodes them all again every turn),
  // the 71 such screenshots a one-card Qwen3.8-27B context holds with the tower (145,152 positions); a request of 64
  // fresh images at the decoder's worst (a 100 MP progressive JPEG of 99 scans, ~6.5 s) would be ~7 minutes of one
  // thread's decode: the request's pixels and decode time are limited besides (below, VisionIface::kRequestPixels).
  uint32_t image_limit = 64;
  // The seconds a request's images may spend decoding (each decode timed, not its wait for room or the tower): once
  // they are past it the images after are refused (400). 30: a request of the largest pictures decodes 4 or 5 of them,
  // 64 screenshots of 1,920 x 1,080 take ~2 s.
  double image_decode_s = 30;
  // --metrics: GET /metrics, Prometheus text under vLLM's metric names (server/metrics.h). false: no route, nothing
  // recorded.
  bool metrics = false;
  // --otlp-traces-endpoint, with --metrics only (the constructor refuses it without): one trace a request, exported as
  // OTLP/HTTP JSON to this URL (server/trace.h). Empty: nothing traced, no exporter thread.
  std::string otlp_traces_endpoint;
  size_t otlp_queue_spans = 4096;   // the most spans queued for the exporter before a request's are dropped
  // B70_LOOP_GUARD (on unless it says off): a chat request whose ids cycle verbatim (server/loop_guard.h) has its reasoning ended, or in the answer
  // is stopped with "length". Not for a request with ignore_eos (a fixed-length run, where the model may write new
  // turns). false: nothing is checked.
  bool loop_guard = true;
  // --reasoning-budget: the most ids of reasoning a chat request writes before the server ends it; a request's own
  // budget (Request::reasoning_budget) wins. < 0: none, 0: none at all.
  int64_t reasoning_budget = -1;
  // --override-generation-config names presence_penalty: its value (in sampling_defaults) replaces the built-in loop
  // default (with_loop_default); false: the model card's, by the prompt's mode (default_presence_penalty).
  bool override_presence = false;
  // system_fingerprint's setup (b70-serve sets it: the export's digest and every flag that changes the sums or the
  // drafts: parallel, max-num-seqs, kv-cache, prefill-backend, prefill-chunk, max-len, spec, spec-max, draft-model
  // ...); the server adds parallel_desc, and a reconfigure's applied change replaces its key's value. Empty: responses
  // carry no system_fingerprint.
  std::map<std::string, std::string> fingerprint_setup;
  // The Messages API's thinking signatures (server/thinking_sign.h): the directory of this install's key and the
  // signed blocks' ids (b70-serve: `thinking` in --prefix-cache-disk's DIR, else
  // ${XDG_STATE_HOME:-~/.local/state}/b70/thinking). Empty: a key for this run only and no store (a block that comes
  // back is restored from its text). thinking_key_file (--thinking-key-file): a key shared by several servers, in
  // place of the directory's own; the constructor refuses one it cannot read.
  std::string thinking_dir, thinking_key_file;
};

struct BatchEngineIface;
class Scheduler;

// The listener while the model loads: b70-serve starts it on Options' host and port before the load and stops it just
// before Server::listen() binds the same port. GET /health and GET /ready answer 503 {"status":"loading"}, GET /version
// the version, /v1/models and the completion routes 503 - a client polling /health (or /v1/models) gets 200 only from
// the Server, which answers GET /ready 200 while its queue takes another request and 503 {"status":"full"} while not.
class LoadingListener {
 public:
  explicit LoadingListener(const Options& opts);
  ~LoadingListener();
  bool start();   // false: the port could not be bound
  void stop();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class Server {
 public:
  // b70-serve --parallel replica: with `batch` (an engine of more than one slot, e.g.
  // cli::ReplicaEngine - one engine per card) every request goes through server::Scheduler: up to slots() at once,
  // each granted a slot, its prefix cache per slot (PrefixSlots over the one host store), --prefix-split-last,
  // MTP / prompt lookup per request, the request log, a client disconnect cancelling its request. `deps.engine`
  // is then not driven (only its properties are read). Null, or one slot: today's serial server, unchanged.
  Server(Deps deps, Options opts, BatchEngineIface* batch = nullptr);
  ~Server();

  bool listen();
  bool start();
  // Cancels every request (each stops at its next decode step or prompt chunk; work already on a card finishes),
  // stops listening and waits for the request threads. Not for a signal handler: b70-serve calls it from a thread.
  void stop();
  int bound_port() const;

 private:
  struct Outcome {
    std::string finish_reason;
    Usage usage;
    std::vector<uint32_t> prompt_ids;
    std::vector<uint32_t> out_ids;
    std::string text;      // the content text (completions: the raw text)
    ParsedOutput parsed;   // chat: reasoning, content and tool calls
    std::string raw_text;  // every generated piece, before any parsing or stop
    std::string stop_sequence;   // the request's stop string that ended it (finish_reason "stop"); empty: none
    // A Messages API request: the generated ids when the first output after the reasoning came (0: none came) - its
    // thinking block is signed over them, streamed or not.
    size_t reasoning_end = 0;
    std::optional<size_t> think_close_pos;   // out_ids index of closing "</think>" token (nullopt: none)
    double t_first_token = 0;
    double t_reasoning_end = 0;   // chat: when the last id whose text was reasoning came (usage.reasoning_tokens)
    // The serial path's host stages (steady seconds, 0 on the scheduler path): generate() entered, the template
    // rendered, the prompt tokenized, the previous request's request-end store waited for, the prefix session begun
    // (restore + prefill).
    double t_generate = 0, t_rendered = 0, t_encoded = 0, t_stored = 0, t_begun = 0;
    PrefixSession::Report prefix;
    int slot = -1;         // the slot (card) that served it under the scheduler; -1 on the serial path
    double t_granted = 0;  // the scheduler granted it a slot (steady seconds; 0 on the serial path or never granted)
    SessionLookupCounts session_lookup;
    // --metrics: the request's speculative iterations, their drafted ids and the drafts kept (its trace's decode span).
    uint32_t spec_rounds = 0, spec_drafted = 0, spec_accepted = 0;
    void spec_step(uint32_t drafted, uint32_t kept) {
      if (drafted == 0) return;   // as Metrics::spec_step: an iteration counts where it drafted
      ++spec_rounds;
      spec_drafted += drafted;
      spec_accepted += std::min(kept, drafted);
    }
    // The request's images (steady seconds; count 0: none): from the first one's encode to the last one's, and the
    // seconds their decodes and tower runs took (--metrics' trace: the `images` span).
    struct Images {
      double t_start = 0, t_end = 0, decode_s = 0, tower_s = 0;
      uint32_t count = 0, encoded = 0;   // encoded: decoded and run through the tower (the rest kept)
    } images;
    bool cancelled = false;   // the client hung up: generation stopped early
    // What the loop guard and the thinking budget did, in order: logged with the request's id once it has one.
    std::vector<GuardVerdict> guard_notes;
  };
  struct Impl;
  struct TextRouter;
  struct ImagePlace;
  // One request's reply in its route's shape (server.cc): the OpenAI objects and chunks, or the Messages API's.
  struct Reply;
  struct OpenAIReply;
  struct MessagesReply;
  std::unique_ptr<Reply> make_reply(const Request& r);   // with the request's id (chatcmpl-, cmpl-, msg_)

  // `gone` is the request's cancel signal - its client has hung up, or the server is stopping: checked before each of
  // its images and their tower runs and before the prefill (ClientGone), at every snapshot point of the prompt pass
  // (PrefixSession::begin's `cancelled`) and before every id (the request then stops as the scheduler's cancel does,
  // its state kept for the prefix cache).
  // A request with images comes with them encoded (`images`, prepare_images: before its turn), its prompt not rendered
  // again.
  struct Prepared {
    std::string prompt;
    ImagePrompt ip;
    Outcome::Images times;
  };
  Outcome generate(const Request& r, const std::shared_ptr<SessionStore>& store,
                   const std::function<void(const Delta&)>& emit,
                   const std::function<bool()>& gone, Prepared* images = nullptr);
  // The serial server's request with image parts, before it takes its turn: the prompt rendered and encoded, its
  // images read, decoded and encoded (holding an image place). Throws BadRequest, Busy (every image place taken) and
  // ClientGone as submit_batched does.
  Prepared prepare_images(const Request& r, std::function_ref<bool()> gone);
  // The serial engine's images of the request that just ended let go (its own turn, its request-end store done): they
  // are not held until the next request.
  void drop_media();
  // The request's prompt text; a format that builds it in pieces (Qwen4) also returns them in `pieces` (else empty: the
  // text is encoded whole), and its image parts' URLs in `images` in the order of their pads. Image parts are refused
  // (BadRequest) without a vision side.
  std::string render_prompt(const Request& r, std::vector<PromptPiece>& pieces, std::vector<std::string>& images,
                            size_t* prefix_piece_end = nullptr, size_t* prefix_char_end = nullptr);
  // The encoded prompt's images read as far as their headers (VisionIface::probe, into `probes`), nothing decoded, and
  // the prompt with each image's pad expanded to its tokens (/tokenize's ids). Refused (BadRequest) before any header
  // is read for more images than --limit-mm-per-prompt, then for an image whose URL or header the vision side refuses
  // (naming it), for images whose tokens leave the prompt no room in `max_len` for a generated token, and for a prompt
  // whose pads are not one an image (its text holds the image token).
  std::vector<uint32_t> probe_images(const std::vector<uint32_t>& ids, const std::vector<std::string>& images,
                                     uint32_t max_len, std::vector<VisionIface::Probe>& probes);
  // The encoded prompt with its images encoded and expanded (server/images.h) - after the request's admission: without
  // images, `ids` as they are, no keys and no media. An image the vision side refuses is the request's 400, naming it;
  // `gone` is asked before each image and before each tower run (ClientGone: the images after it are not encoded).
  ImagePrompt with_images(std::vector<uint32_t> ids, const std::vector<std::string>& images,
                          const std::vector<VisionIface::Probe>& probes, std::function_ref<bool()> gone,
                          Outcome::Images& times);
  // the scheduler path - submit (throws BadRequest, or Busy when the queue is full, or for an image request when every
  // image place is taken, before its images are decoded), then wait for the request's deltas; `emit` returns false, or `gone` (asked during its images, and
  // polled while nothing arrives) true, when the client is gone (the request is then cancelled).
  struct BatchedRun;
  std::shared_ptr<BatchedRun> submit_batched(const Request& r, std::function_ref<bool()> gone);
  Outcome wait_batched(BatchedRun& run, std::function_ref<bool(const Delta&)> emit,
                       std::function_ref<bool()> gone);
  void cancel_batched(BatchedRun& run);
  void handle_batched(const httplib::Request& request, httplib::Response& response, const Request& parsed,
                      double t_start);
  // --request-timeout: the reply of a request whose time ran out before it started (in the queue, or reading its
  // images): no output, finish_reason "timeout", streamed or not.
  void late_reply(httplib::Response& response, const Request& parsed, double t_start);
  void generate_tail(const Request& r, const std::string& prompt, uint32_t max_tokens,
                     const std::shared_ptr<SessionStore>& store, Outcome& outcome, const std::function<void(const Delta&)>& emit,
                     std::function_ref<bool()> gone);
  // `queue`: refused (Full) when the queue is full; the reconfigure route waits its turn whatever the queue holds.
  // `until` (steady seconds; 0: none): a request still waiting then leaves the queue (Late), its ticket skipped.
  enum class Turn { Taken, Full, Late };
  Turn acquire(uint64_t& ticket, bool queue = true, double until = 0);
  void release();
  void wait_stored();   // the previous streamed request's request-end store, done
  bool bind();
  enum class Route { Completions, Chat, Messages };
  void handle(const httplib::Request& request, httplib::Response& response, Route route);
  // A Messages API body as the chat Request, its thinking blocks restored through the signer (one log line counts the
  // ones left out). Throws BadRequest.
  Request parse_messages_request(const std::string& body);
  // The signature of a thinking block the server wrote: `out_ids` up to the model's close of its reasoning, and its text.
  std::string sign_thinking(const std::vector<uint32_t>& out_ids, const std::string& text);
  // POST /v1/messages/count_tokens: the prompt's ids counted as /v1/messages would prefill them.
  void count_tokens(const httplib::Request& request, httplib::Response& response);
  // The ids a request would prefill, each image's pad expanded from its header (/tokenize, count_tokens).
  std::vector<uint32_t> prompt_ids(const Request& parsed);
  // POST /tokenize: text or a chat body -> the ids a request would prefill.
  void you_make_me_wanna_meow(const httplib::Request& request, httplib::Response& response);
  // POST /detokenize: ids -> their text, special tokens kept.
  void you_make_me_wanna_hiss(const httplib::Request& request, httplib::Response& response);
  void reconfigure(const httplib::Request& request, httplib::Response& response);
  void reset_to_load(const httplib::Request& request, httplib::Response& response);
  // The keys of the server's own options in a reconfigure's settings (prefix-cache-gb, prefix-cache-disk-gb; with several requests
  // prefill-chunk and spec-fixed-k), applied to opts_ or refused into `done`; the other keys stay in `settings`.
  void own_settings(nlohmann::json& settings, Reconfigured& done);
  // A server of several requests: the scheduler (and the prefix cache per slot) over opts_; the restart after a
  // control route stops it, puts the engine back to its loaded state and starts it again, the cache empty (`restart`:
  // a disk tier that cannot start again leaves it in RAM alone).
  void start_scheduler(bool restart);
  void restart_scheduler();
  // A server of several requests: the control route's turn - the requests submitted before it finish, those after it
  // wait for end_turn(). With `if_idle` it is not taken (false) while a request runs or another turn is held.
  bool batch_turn(bool if_idle);
  void end_turn();
  // The speculative state the options and the engine decide (the constructor's checks, lookup inside DFlash / MTP,
  // the per-step draft choice) - at construction and after a reconfigure.
  void configure_spec();
  void log_request(const Request& r, const std::string& body, double t_start, const Outcome& outcome);
  // --metrics: a finished request into the counters and histograms; meter_failed: one that failed with no outcome (an
  // engine error, or `gone`: cancelled before its prefill).
  void meter(const Request& r, double t_start, const Outcome& outcome);
  void meter_failed(const Request& r, double t_start, bool gone, const char* error);
  // --otlp-traces-endpoint: the request's spans to the exporter - the request (its parent the traceparent header's),
  // and below it the queue wait, the prompt pass and the decode, from the times `q` holds; a failed request (null
  // `outcome`) is its request span alone, its status the error.
  void trace(const Request& r, const Metrics::Request& q, const Outcome* outcome, const char* error);
  // The loop guard's and the thinking budget's lines for the request `id`.
  static void log_guard(const std::string& id, const Outcome& outcome);
  // The ids of the model's close-of-reasoning text, tokenised once on first use (GuardTags::close_text).
  const std::vector<uint32_t>& guard_close_ids(const std::string& close_text);
  // The request's sampling with the server-side penalties (with_loop_default: the model's loop default for the
  // prompt's mode unless the override names presence_penalty), the tool-call markers set in `seen` for the exemption.
  Sampling request_sampling(const Request& r, const std::string& prompt, SeenIds& seen);
  // The guard of one chat request (null when neither the loop guard nor a budget applies to it).
  std::unique_ptr<LoopGuard> make_guard(const Request& r, const std::string& prompt) const;
  // tool_choice (Request::ToolChoice) on one chat request's text rules and sampling: none's call markers banned from
  // the first id, required's or a named tool's ToolOpener set. Where a ban may apply, a greedy request on an engine
  // that redraws banned ids (`redraws`) keeps `s` and gets TextRouter::masked; any other samples on the host.
  void tool_choice_setup(const Request& r, const std::string& prompt, TextRouter& text, Sampling& s, bool redraws);
  // Structured output (server/structured_output.h): the request's grammar over its output (null: it asks for none),
  // compiled once a spec and kept; `prompt` says whether the output opens in the reasoning. Throws BadRequest.
  std::unique_ptr<grammar::Constraint> make_constraint(const Request& r, const std::string& prompt);
  // Why the chat format refuses the request's structured output (a 400 before it runs); empty: it does not.
  std::string structured_refusal(const Request& r) const;
  // The ids of the call the request's ToolOpener writes now (it is due); its markers from the answer start on banned.
  std::vector<uint32_t> tool_open_ids(TextRouter& text);
  // --session-record: the request's record on its own thread, after the response (beside log_request).
  void record_session(const Outcome& outcome);
  void remember_turn(const Request& r, const Outcome& outcome);
  void finish_request();   // the request-end snapshot, after the last frame
  bool stopping() const;   // stop() has begun: part of every request's cancel signal

  Deps deps_;
  Options opts_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace server
