// b70-serve -- the OpenAI-compatible server over the replayed runtime::Engine (Qwen3.8) and the other families'
// engines, picked by config.json's model_type; with --parallel tp over runtime::TpEngine, Qwen3.8 with every layer
// split over two B70s.
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <print>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cli/bf16_serve.h"
#include "cli/dflash_args.h"    // --spec dflash
#include "cli/drafter_origin.h"
#include "cli/dropped_models.h"
#include "cli/flags.h"
#include "cli/hardware_gate.h"
#include "cli/inkling2_decode.h"   // Inkling 2 Mini's one-card plan and refusal
#include "cli/inkling2_serve.h"
#include "cli/d1_serve.h"   // d1-Omni-2B: one pass a request, POST /v1/d1/slots
#include "cli/stdout_to_stderr.h"
#include "cli/qwen3_decode.h"
#include "cli/qwen3_serve.h"
#include "cli/mistral5_decode.h"
#include "cli/mistral5_serve.h"
#include "cli/stop_on_signal.h"   // SIGINT / SIGTERM: the stop on a thread, a second signal exits
#include "cli/max_len.h"
#include "cli/parallel_auto.h"
#include "cli/pipeline_args.h"
#include "cli/pipeline_serve_adapter.h"
#include "cli/prefill_chunk.h"
#include "cli/prefix_cache_size.h"
#include "cli/qwen4exp_chat.h"
#include "cli/qwen4exp_dflash.h"
#include "cli/qwen4exp_serve.h"
#include "cli/replica_engine.h"     // --parallel replica
#include "cli/slots_engine.h"      // sequence slots on one card
#include "cli/served_name.h"
#include "cli/serve_reconfigure.h"
#include "cli/spec_args.h"
#include "cli/serve_adapters.h"
#include "cli/inkling_vision_side.h"   // --vision: Inkling 2 Mini's image input
#include "cli/vision_side.h"           // --vision: the Qwen family's image input
#include "common/json.h"
#include "kernels/dflash_kernels.h"   // the Flash-Next drafter's candidate count
#include "kernels/kernels.h"
#include "kernels/vision/vision_kernels.h"   // the M-RoPE sections the _MR builds bake
#include "l0/context.h"
#include "loader/flash_next_dflash.h"
#include "loader/lm_head_int8.h"
#include "loader/loader.h"
#include "loader/qwen4exp_loader.h"
#include "loader/snapshot.h"
#include "loader/trained_context.h"
#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/engine.h"
#include "runtime/inkling2/inkling2_engine.h"
#include "runtime/inkling2/inkling2_tp_engine.h"
#include "runtime/inkling2/inkling2_window.h"
#include "runtime/pipeline_plan.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/backend.h"
#include "runtime/tp_engine.h"   // --parallel tp
#include "runtime/tp_plan.h"
#include "runtime/verify_attn.h"   // the 64-row list's per-depth cap (the startup line)
#include "runtime/vram_bars.h"
#include "cli/tp_dflash.h"
#include "cli/tp_pair.h"
#include "runtime/dflash/tp_dflash_drafter.h"
#include "server/api_key.h"
#include "server/flash_next_dflash2_calib_seed.h"
#include "server/lookup_in_dflash.h"   // lookup inside DFlash's constants (the startup line)
#include "server/qwen38_dflash2_calib_seed.h"
#include "server/qwen4_dflash2_calib_seed.h"
#include "server/server.h"
#include "server/thinking_sign.h"
#include "server/trace.h"
#include "server/update_check.h"

namespace cli {
// One card's Qwen4 / Flash-Next requests on the KV page pool under
// cli::SlotsEngineT: a lone request is its own
// adapter's (its own verify lists), a step of several rows one Qwen4ExpEngine::draft_rows list a draft step (MTP) or
// the drafter's batched draft (Qwen4ExpEngine::draft_tap_rows), and one verify_rows list (each request's 4 rows: K <= 3
// a request; beside the drafter two requests 8 rows each, K <= 7, three one at 8), the prompt pieces of several requests one pass (Qwen4ExpEngine::prefill_runs).
template <> struct SlotsTraits<runtime::qwen4exp::Qwen4ExpEngine> {
  using E = runtime::qwen4exp::Qwen4ExpEngine;
  using Adapter = pp::PipelineEngineAdapterT<E>;
  using Run = E::Run;
  static constexpr size_t V = model::Qwen35::kVocab;
  static constexpr bool kMtp = true, kCommitTogether = false, kLookupInside = false, kDflashLookup = true;
  static std::unique_ptr<Adapter> adapter(E& e, uint32_t vocab, uint32_t k, bool lookup, bool dflash) {
    return std::make_unique<Adapter>(e, vocab, e.vocab(), k, lookup, dflash, dflash);
  }
  static l0::Context& context(E& e) { return e.context(); }
  static uint32_t prefill_tail(E&) { return 0; }   // Qwen4ExpEngine::prefill's own cut
  static uint32_t prefill_cap(E& e) { return e.model().pf_rows; }
  static constexpr bool kPass = true;
  static uint32_t passes(E&) { return 1; }
  static uint32_t pass_rows(E& e) { return e.model().pf_rows; }
  static uint32_t pending(E& e) { return e.pending(); }
  static uint32_t pending(E& e, Adapter&, const server::Sampling&) { return e.pending(); }
  static void set_draft(E& e, uint32_t t, uint32_t id) { e.set_draft_input(t, id); }
  static void rows(E& e, Adapter&, float* host, uint32_t r0, uint32_t n) { e.read_rows_logits_into(host, r0, n); }
  // the step's rows [r0, r0 + n) as candidates in one read (false: each request reads its own)
  static bool rows_top(E& e, uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
    return e.read_rows_top_logits_into(ids, logits, r0, n);
  }
  static void draft(E& e, Adapter&, float* host, uint32_t t) { e.read_draft_logits_into(host, t); }
  static void draft_row(E& e, Adapter&, float* host, uint32_t m) { e.read_draft_row_logits_into(host, m); }
  static void draft_row_top(E& e, uint32_t* ids, float* logits, uint32_t m) {
    e.read_draft_row_top_logits_into(ids, logits, m);
  }
  static void draft_top(E& e, uint32_t* ids, float* logits, uint32_t t) { e.read_draft_top_logits_into(ids, logits, t); }
  // the drafter beside the row lists (build_rows built them for it)
  static bool dflash(E& e) { return e.tap_drafter() != nullptr && e.rows_built(); }
  static bool samples(E& e) { return e.tap_samples(); }
  static void draft_rows(E& e, const std::vector<SlotDraft>& runs, const std::vector<uint32_t>&) {
    std::vector<E::DraftRun> r;
    for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
    e.draft_tap_rows(r);
  }
  static const runtime::dflash::DFlashDraftOut& readback(E& e, uint32_t slot) { return e.tap_readback(slot); }
  // a row step's run verifies at most this many drafts (its row group's lists: 8 rows each of two, one of three,
  // else 4; a step over both groups the 32-row list's 4); row_price: the step's price over the runs' drafts
  // (infinity when no list takes them)
  static uint32_t row_k(E& e, const std::vector<uint32_t>& slots, uint32_t slot) { return e.run_max_k(slots, slot); }
  static double row_price(E& e, const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) {
    return e.rows_price(slots, ks);
  }
  static const uint32_t* verify_rows(E& e, const std::vector<Run>& runs, const std::vector<uint32_t>&,
                                     const std::vector<std::vector<uint32_t>>&) {
    e.verify_rows(runs);
    return e.rows_ids();
  }
  static void commit(E& e, Adapter&, uint32_t j, uint32_t next, bool defer) { e.commit(j, next, defer); }
  static void seed_key(Adapter& a, const server::Sampling& s) { a.seed_key(s); }
  static uint64_t key(Adapter& a) { return a.key_; }
  static void count(Adapter& a, uint32_t k, uint32_t accepted, uint32_t ids) {
    if (k > 0) {
      ++a.mtp_iters;
      a.mtp_drafted += k;
      a.mtp_accepted += accepted;
    }
    a.gen_tokens_ += ids;
  }
  static void count_k(Adapter& a, uint32_t k) { ++a.mtp_iters_at_k[k]; }
};
// tp's Qwen4-35B-A3B requests beside the DFlash 2 drafter under cli::SlotsEngineT: a lone request is its own adapter's
// (its own verify lists), a step of several one batched split draft (Qwen4ExpTpEngine::draft_tap_rows) and one 16-row
// verify a card a row group (verify_rows; past 4 requests two groups by slot: in a group two requests 8 rows each,
// K <= 7; three one at 8 rows, the others 4; four 4 rows each, K <= 3; one its own verify; a step over both groups one
// 32-row list a card, 4 rows each, K <= 3), the
// prompt pieces of
// several requests one call of up to kTpPfChunks passes in flight (Qwen4ExpTpEngine::prefill_runs). No MTP head here
// (the drafter serves in its place).
template <> struct SlotsTraits<runtime::qwen4exp::Qwen4ExpTpEngine> {
  using E = runtime::qwen4exp::Qwen4ExpTpEngine;
  using Adapter = pp::PipelineEngineAdapterT<E>;
  using Run = E::Run;
  static constexpr size_t V = model::Qwen35::kVocab;
  static constexpr bool kMtp = false, kCommitTogether = false, kLookupInside = false, kDflashLookup = true;
  static std::unique_ptr<Adapter> adapter(E& e, uint32_t vocab, uint32_t k, bool lookup, bool dflash) {
    return std::make_unique<Adapter>(e, vocab, e.vocab(), k, lookup, dflash, dflash);
  }
  static l0::Context& context(E& e) { return e.context(); }
  static uint32_t prefill_tail(E&) { return 0; }
  // a group of chunks a cut (the cards' chunks in flight kept), as a request a thread cuts them
  static uint32_t prefill_cap(E& e) { return runtime::qwen4exp::kTpPfChunks * e.model().pf_rows; }
  static constexpr bool kPass = true;
  static constexpr uint32_t kPasses = runtime::qwen4exp::kTpPfChunks;
  static uint32_t pass_rows(E& e) { return e.model().pf_rows; }
  static uint32_t pending(E& e) { return e.pending(); }
  static uint32_t pending(E& e, Adapter&, const server::Sampling&) { return e.pending(); }
  static void rows(E& e, Adapter&, float* host, uint32_t r0, uint32_t n) { e.read_rows_logits_into(host, r0, n); }
  // the step's rows [r0, r0 + n) as candidates in one read (false: each request reads its own)
  static bool rows_top(E& e, uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
    return e.read_rows_top_logits_into(ids, logits, r0, n);
  }
  static bool dflash(E& e) { return e.tap_drafter() != nullptr && e.rows_built(); }
  static bool samples(E& e) { return e.tap_samples(); }
  static void draft_rows(E& e, const std::vector<SlotDraft>& runs, const std::vector<uint32_t>&) {
    std::vector<E::DraftRun> r;
    for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
    e.draft_tap_rows(r);
  }
  static const runtime::dflash::DFlashDraftOut& readback(E& e, uint32_t slot) { return e.tap_readback(slot); }
  // row_k / row_price by each run's row group (its slot's: past 4 requests two, a list each; a step over both the
  // 32-row list)
  static uint32_t row_k(E& e, const std::vector<uint32_t>& slots, uint32_t slot) { return e.run_max_k(slots, slot); }
  static double row_price(E& e, const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) {
    return e.rows_price(slots, ks);
  }
  static const uint32_t* verify_rows(E& e, const std::vector<Run>& runs, const std::vector<uint32_t>&,
                                     const std::vector<std::vector<uint32_t>>&) {
    e.verify_rows(runs);
    return e.rows_ids();
  }
  static void commit(E& e, Adapter&, uint32_t j, uint32_t next, bool defer) { e.commit(j, next, defer); }
  static void seed_key(Adapter& a, const server::Sampling& s) { a.seed_key(s); }
  static uint64_t key(Adapter& a) { return a.key_; }
  static void count(Adapter& a, uint32_t k, uint32_t accepted, uint32_t ids) {
    if (k > 0) {
      ++a.mtp_iters;
      a.mtp_drafted += k;
      a.mtp_accepted += accepted;
    }
    a.gen_tokens_ += ids;
  }
  static void count_k(Adapter& a, uint32_t k) { ++a.mtp_iters_at_k[k]; }
};
}  // namespace cli

namespace {

using cli::StdoutToStderr;

// The listener that answers while the model loads (GET /health 503); listen_until_stopped hands its port to the server.
server::LoadingListener* g_loading = nullptr;

std::atomic<httplib::Server*> g_d1{nullptr};   // d1-Omni-2B's route while it listens

// The flags (cli/flags.h: each member is its flag, its default and its --help text).
using cli::flags::Arg;
using cli::flags::Help;
using cli::flags::Hidden;
using cli::flags::Section;
struct Flags {
  [[=Help("", "Mistral 5: quantize the output projection to INT4 g64 (changes logits).")]]
  bool m5_int4_head = false;
  [[=Help("", "Mistral 5: two-stage 2-bit Lloyd-Max funnel output projection with CPU INT8 Stage-2 rescore (193 MiB VRAM, 769 MiB RAM).")]]
  bool m5_funnel_head = false;
  [[=Help("", "Mistral 5: quantize the router to INT8 (can change expert choices).")]]
  bool m5_int8_gate = false;
  [[=Help("N", "Mistral 5 expert workers, physical cores first (0 uses the physical core count).")]]
  uint32_t m5_cpu_threads = 0;
  [[=Help("GB", "Mistral 5 host budget in decimal GB, including prefix cache, draft experts\n"
                "and the optional funnel head (0 for automatic).")]]
  Arg<std::string> ram_gb{"0"};
  [[=Help("S", "speculative decoding: auto, off, mtp, dflash. auto: the model's MTP head\n"
               "(Qwen3.8, Qwen3.8-Flash-Next); Qwen3.8's DFlash 2 drafter instead when it\n"
               "is in the HF cache and a card serves at most 4 requests; Qwen3.8-Flash-Next's on\n"
               "tp; Qwen4-35B-A3B's on one card, replica and tp; Inkling 2 Mini's DFlash 2 drafter\n"
               "when downloaded, else its DSpark drafter. The startup log says which. dflash (Qwen3.8) runs the DFlash drafter and (one card, tp,\n"
               "replica) also copies earlier repeats (prompt lookup). Greedy output unchanged.")]]
  std::string spec = "auto";
  [[=Help("K", "the proposer's cap: 1..3 drafts (mtp), 1..7 (dflash).", "the most")]]
  Arg<uint32_t> spec_max;   // its range is the proposer's: checked below
  [[=Help("P", "--spec dflash's drafter. Qwen3.8: urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound\n"
               "(packed int4) or z-lab/Qwen3.8-27B-DFlash2 (int8 at load); --spec auto takes the first\n"
               "in the HF cache, --spec dflash needs it named. Inkling DFlash 2: packed int4 g64\n"
               "export or bf16 release (loaded as int8). Qwen3.8-Flash-Next, Qwen4-35B-A3B: their\n"
               "drafter from the HF cache when not named: our packed int4 export, else the bf16 release\n"
               "(int8 at load).")]]
  Arg<std::string> draft_model;
  [[=Help("N", "how many requests run at once (vLLM's flag); the context follows. 1:\n"
               "one request at the largest context that fits. N > 1 (Qwen3.8): the\n"
               "requests share the card's KV cache pages, and any one may grow to all of them\n"
               "(up to the trained context or --max-len); one card up to 4, two cards (replica,\n"
               "a pool each) up to 8. A request that finds no page left finishes with \"length\"\n"
               "and is logged. Qwen3.8-Flash-Next: 2 to 4, on tp; Qwen4-35B-A3B: up to 4 on\n"
               "one card or tp, up to 8 on replica (the requests' KV on one page pool a card).")]]
  Arg<uint32_t> max_num_seqs{1};   // (cli/pipeline_args.h)
  [[=Help("auto|L", "auto: the largest context that fits beside the weights (with\n"
                    "--max-num-seqs, the most one request may use), at most the trained one; L: exactly\n"
                    "L, any multiple of 256 up to the trained context, refused if it does not fit.")]]
  std::string max_len = "auto";
  [[=Help("P", "auto: Qwen3.8 on two cards runs tp at --max-num-seqs 1 with --max-len\n"
               "auto and replica at --max-num-seqs above 1; Qwen3.8-Flash-Next and Qwen4-35B-A3B on\n"
               "two cards run tp (replica-tp on four at --max-num-seqs above 1); otherwise one card\n"
               "when the model and the asked context fit it, else tp; 1: one card. Qwen3.8-Flash-Next\n"
               "runs on two cards only (tp, replica-tp): one visible card, 1 and replica are refused.\n"
               "replica (Qwen3.8, Qwen4-35B-A3B, Inkling 2 Mini): the model on both cards, one engine\n"
               "each - --max-num-seqs 2 to 8 (2 when not given: one request a card), each\n"
               "exactly what it is alone; Qwen3.8's --spec dflash: a drafter on each card,\n"
               "--max-num-seqs 2.\n"
               "tp (Qwen3.8, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini): every layer split\n"
               "over both cards (needs peer access) - one request at a time, faster (the Qwen4\n"
               "family: or --max-num-seqs 2 to 4); --spec auto / mtp / dflash.\n"
               "replica-tp (four cards): two pairs of cards behind one server, each pair tp -\n"
               "--max-num-seqs up to 16.")]]
  cli::Parallel parallel = cli::Parallel::Auto;
  [[=Help("", "a request's output the same as a cold run's on every hit of the prefix cache: a follow-up turn over\n"
              "an earlier answer restores the prompt pass's snapshot before it and computes the answer's ids again,\n"
              "instead of resuming from the state decode wrote. Costs the answer's ids in the next turn's prompt\n"
              "pass. Qwen3.8-27B's prompt pass also keeps one attention form for a short turn deep in the cache, so a\n"
              "hit restores within 71 ids of the prompt's end (a 16-row turn at 32k keys 75 -> 126 ms on one card).")]]
  bool deterministic = false;
  [[=Help("H", "the address to listen on.")]] std::string host = "0.0.0.0";
  [[=Help("P", "the port to listen on.")]] uint32_t port = 8000;
  [[=Help("NAME", "the name /v1/models lists the model under (vLLM's flag); without it the model's own - the\n"
              "repo id, or the directory's.")]]
  std::string served_model_name;
  [[=Help("DIR", "write DIR/NNNNNN.json per request (timings, ids, text).")]] std::string log_requests;
  [[=Help("", "GET /metrics: Prometheus text under vLLM's metric names, so vLLM's Grafana dashboard reads it as is\n"
              "(the startup log says where to get it).")]]
  bool metrics = false;
  [[=Help("URL", "with --metrics: one OpenTelemetry trace a request (the request; its queue wait, prompt pass and\n"
                 "decode below it), sent as OTLP/HTTP JSON to URL, e.g. http://localhost:4318/v1/traces (vLLM's flag);\n"
                 "a request's traceparent header is its parent. Refused without --metrics.")]]
  std::string otlp_traces_endpoint;
  [[=Help("", "record each request's token ids under ~/.cache/b70/session-lookup (at most 256 MiB per\n"
              "vocabulary, oldest first); nothing leaves the machine. For a server one person uses: on a\n"
              "shared server one user's speed can reveal whether a text was in another's sessions.")]]
  bool session_record = false;
  [[=Help("", "draft repeated text from earlier recordings and tracked files added with b70-lookup.\n"
              "Works with or without --session-record, where the drafter supports prompt lookup.")]]
  bool session_lookup = false;
  [[=Help("auto|N", "the prefix cache in SYSTEM RAM (pinned host memory), GiB. auto:\n"
                    "min(32, half the RAM, available - 8), off below 4; 0 = off.")]]
  std::string prefix_cache_gb = "auto";   // (cli/prefix_cache_size.h)
  [[=Help("DIR", "also keep the prefix cache's entries in DIR: they outlive their eviction from RAM and a restart\n"
                 "(needs the RAM cache; entries are read back through it). Off without it.")]]
  std::string prefix_cache_disk;
  [[=Help("auto|N", "the most DIR may hold, GiB, counting every model's files in it (the oldest used go first).\n"
                    "auto: half of what the filesystem can give it, at most 64 GiB; refused below 1 GiB.")]]
  std::string prefix_cache_disk_gb = "auto";
  [[=Help("F", "/v1/messages: sign thinking blocks with the key in F (32 bytes or more, e.g. head -c 32 /dev/urandom),\n"
               "shared by every server behind one load balancer, so a block one signed verifies on another.\n"
               "Refused at start when F cannot be read. Without it each server makes and keeps its own key.")]]
  std::string thinking_key_file;
  [[=Help("N", "the most requests that may wait for a turn beyond the ones running; one more gets 429\n"
               "with Retry-After (an OpenAI error, or the Messages API's rate_limit_error) and GET /ready answers\n"
               "503 while the queue is full. Without it 4 may wait and the next gets 503.")]]
  Arg<uint32_t> max_queued_requests;
  [[=Help("S", "end a request S seconds after it arrived (its wait in the queue counted) with the output it has,\n"
               "finish_reason \"timeout\" (the Messages API's stop_reason max_tokens), streamed or not. 0: no limit.")]]
  uint32_t request_timeout = 0;
  [[=Help("KEY", "a request that sends a key (Authorization: Bearer KEY; /v1/messages also x-api-key: KEY) must send\n"
                 "this one, or gets 401; one that sends none is served. /health, /ready and /metrics are never\n"
                 "checked. Without the flag, B70_API_KEY from the environment (out of the process list).")]]
  Arg<std::string> api_key;
  [[=Help("", "chat requests: prefill to len - 1 and run the last id as one decode\n"
              "step, so a thinking model's next turn is a prefix cache hit right there (agentic sessions;\n"
              "off for benchmarks and the golden gates).")]]
  bool prefix_split_last = false;
  [[=Help("N", "chat requests: the most tokens of reasoning before the server writes its close and the model\n"
               "answers (llama.cpp's flag; a request's reasoning_budget_tokens, thinking_budget_tokens or\n"
               "thinking_token_budget wins). -1: no cap, 0: no reasoning at all.")]]
  std::string reasoning_budget = "-1";
  [[=Help("JSON", "vLLM's flag: sampling defaults over the model's generation_config.json, e.g.\n"
                  "'{\"temperature\": 0.6, \"top_p\": 0.95, \"top_k\": 20, \"presence_penalty\": 1.5}' (also\n"
                  "min_p, repetition_penalty, frequency_penalty). A request's own fields win. Any penalty, or\n"
                  "top_k above 64, reads each token's whole vocabulary row back: slower decode. Between the file\n"
                  "and the flag a built-in loop default: presence_penalty 1.5 on Qwen3.8, Flash-Next and Qwen4 with\n"
                  "thinking off (0 with it on), 0.5 on Kolibri-1 and Inkling, for sampled requests; the flag's\n"
                  "presence_penalty replaces it (0: off). The server's presence and frequency penalties skip the\n"
                  "ids inside a tool call; a request's own apply everywhere. Greedy requests never get the default.")]]
  std::string override_generation_config;
  [[=Help("N", "Qwen3.8-Flash-Next only: load its first N layers (development mode, tp); without it\n"
                    "the whole model is served, the experts that do not fit the cards read from pinned\n"
                    "host memory. Its int8 n-gram table is <snapshot>/ple-int8/ (in our model repo) or <snapshot>-ple-int8/;\n"
                    "its routing profile <snapshot>/expert-profile.safetensors (in our model repo) or\n"
                    "<snapshot>-expert-profile.safetensors.")]]
  Arg<std::string> layers;   // (until the full model fits)
  [[=Help("", "how experts held in host RAM are served: auto picks per step from a\n"
              "startup measurement (default), gpu reads them over PCIe into the card, cpu\n"
              "computes them on the CPU.")]]
  runtime::qwen4exp::CpuExperts::Mode host_experts = runtime::qwen4exp::CpuExperts::Mode::Adaptive;
  [[=Help("off|on|P", "image input: the model's vision tower on card 0 (1.2 GB of VRAM at the default\n"
                      "--vision-max-pixels, taken from the context). off: image parts are refused. on: the\n"
                      "checkpoint's own tower; P: another checkpoint's tower and image processor, a directory\n"
                      "or HF repo id (the model's release).")]]
  std::string vision = "off";   // (cli/vision_side.h)
  [[=Help("N", "the largest image, pixels: a larger one is scaled down to it as the image\n"
               "processor does (2048 x 2048: 4,096 image tokens). The tower's scratch grows with it. Inkling\n"
               "2 Mini's processor never rescales (40 x 40 pixel tiles), so there a larger image is refused.")]]
  Arg<uint32_t> vision_max_pixels{4194304};
  [[=Help("N", "the smallest image, pixels: a smaller one is scaled up to it as the image processor does\n"
               "(default: the checkpoint's own, 65,536; vLLM's mm-processor-kwargs min_pixels). A 512 x 208\n"
               "picture is 96 image tokens at 65,536 and 540 at 524,288. At most --vision-max-pixels.\n"
               "Inkling 2 Mini's processor never rescales, so it takes none.")]]
  Arg<uint32_t> vision_min_pixels;
  [[=Help("JSON", "vLLM's flag: the most images one request may hold, '{\"image\": N}' (images are the only\n"
                  "kind taken); a request of more is refused before any of them is read. 64: about the 60\n"
                  "1,920 x 1,080 screenshots whose features the server keeps (an agent sends every earlier one\n"
                  "each turn) and the 71 a one-card Qwen3.8-27B context holds; 64 fresh images at the decoder's\n"
                  "worst (a 100 MP progressive JPEG, ~6.5 s each) are ~7 minutes of decode for that request.")]]
  Arg<std::string> limit_mm_per_prompt{R"({"image": 64})"};
  [[=Help("", "Qwen3.8-Flash-Next's n-gram table (51.8 GB): ssd reads its rows from the\n"
              "model's ple-int8/ folder on its drive as each step needs them (wants a fast\n"
              "NVMe; ~51 GB less host memory), ram pins it in host memory (the same\n"
              "output), auto: ram when host memory holds it, else ssd.")]]
  Arg<cli::qwen4exp::DecodeArgs::PleTable> n_gram_location{cli::qwen4exp::DecodeArgs::PleTable::Ssd};
  [[=Hidden{}]] Arg<cli::qwen4exp::DecodeArgs::PleTable> ple_table;   // --n-gram-location's name in 1.3.0, still read
  [[=Help("DIR", "Qwen3.8-Flash-Next: keep its repacked weights in DIR (53 GB int3, 68 GB int4). The\n"
                 "first load writes them; a later load of the same checkpoint and layout reads\n"
                 "them instead of repacking (tp 70 -> 42 s). Off without it; other models load without it.")]]
  std::string weights_cache;
  [[=Help("auto|serial", "Stream the original BF16 Qwen3.8-27B from VRAM, RAM and SSD on one card.\n"
                          "auto uses lossless 3-bit+escape BF16 compression, hybrid CPU AVX-512 + GPU XMX\n"
                          "execution, async copy engine, O_DIRECT read-ahead, and lossless speculative\n"
                          "decoding (official BF16 MTP + wide prompt lookup, --spec auto|mtp|off); serial\n"
                          "waits for each uncompressed read. One text request, BF16 KV and output head.\n"
                          "Automatic context up to 16384 tokens.")]]
  Arg<std::string> stream_bf16;
  [[=Section("\n  Still being measured (they go when their numbers decide):\n"),
    =Help("bf16|int8", "the KV cache's form; int8 halves it.", "bf16")]]
  std::string kv_cache;   // empty: runtime::default_kv_cache()
  [[=Help("",
          "the prompt pass: bf16, or int8 - every prompt linear, the context (it turns on\n"
          "--kv-cache int8) and the attention scores: 40-47 % faster prompts than bf16 on\n"
          "Qwen3.8-27B; the most likely next token differs at 3 of 585 positions, 0 of 12 long\n"
          "exact-copy tool calls changed.",
          "l0")]] Arg<runtime::PrefillBackend> prefill_backend;
  [[=Section("\n  Developer:\n"),
    =Help("", "Draft --spec-max ids every round and verify them all (MTP, DFlash), instead of the\n"
              "count the measured round costs pick, so two builds write the same text in an A/B.\n"
              "For A/B ratios only: the served numbers users get come from the adaptive count.")]]
  bool spec_fixed_k = false;
  [[=Help("auto|4k|8k|16k|N", "The prompt pass's chunk width. auto is the planner's pick for the model, context and\n"
                              "prompt pass; a width (4k, 8k, 16k, or rows) plans that scratch and is refused at startup\n"
                              "when the model's prompt-pass binaries are not built that wide or the plan does not fit.\n"
                              "A wider chunk reads each weight slab fewer times and takes the VRAM of the expert cache\n"
                              "or the context. With several requests (--max-num-seqs above 1, --parallel replica) it is\n"
                              "also the most prompt ids one request gets in a prefill call: a multiple of 64.",
                  "auto")]]
  Arg<std::string> prefill_chunk;
};

// POST /v1/control/reconfigure (cli/serve_reconfigure.h): what run() resolved - the proposer, --host-experts - for the
// serve paths to complete with their adapter and engine.
cli::InPlace g_in_place;

// Sets options.reconfigure for a server over `adapter`: the proposer it was built with switched through set_spec. Last
// before the server, after every speculative option (the options it started with are what "on" restores).
template <class Adapter>
void reconfigure_in_place(server::Options& options, Adapter& adapter, bool dflash, bool dflash_lookup,
                          cli::InPlace in = g_in_place) {
  in.set_proposer = [&adapter, dflash, dflash_lookup](uint32_t k, bool on) {
    adapter.set_spec(on ? k : 0, false, on && dflash, on && dflash_lookup);
  };
  options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
}

void usage() {
  std::print(stderr,
             "usage: b70-serve <snapshot-or-repo> [--spec auto|off|mtp|dflash] [--max-num-seqs N]\n"
             "                 [--max-len auto|L] [--parallel auto|1|replica|replica-tp|tp] [--host 0.0.0.0] [--port 8000]\n"
             "                 [--served-model-name NAME]\n"
             "\n"
             "  The model is chosen from the checkpoint's config.json (Qwen3.8, Qwen3.8-Flash-Next,\n"
             "  Qwen4-35B-A3B, Inkling 2 Mini) and served under its name (the repo id, or the\n"
             "  directory's; --served-model-name gives it another). Everything else - the device memory the plan leaves free,\n"
             "  the int8 lm_head, the drafter's form, the speculative cost tables, the tokenizer, the chat\n"
             "  template and the generation defaults (the snapshot's) - the engine decides; what does not fit\n"
             "  is refused at startup, naming why. Cards: Intel Arc Pro B70, B65, B60 or Intel Arc B580. Two cards must\n"
             "  be the same model with peer access. ZE_AFFINITY_MASK picks which the driver shows.\n"
             "\n"
             "{}",
             cli::flags::help<Flags>(18));
}

nlohmann::json generation_config(const std::string& snapshot_dir) {
  std::ifstream input(snapshot_dir + "generation_config.json");
  if (!input) throw std::runtime_error("cannot open '" + snapshot_dir + "generation_config.json'");
  nlohmann::json config;
  input >> config;
  return config;
}

std::vector<uint32_t> eos_ids(const std::string& snapshot_dir) {
  try {
    return server::generation_eos_ids(generation_config(snapshot_dir));   // an integer or a list
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(error.what());
  }
}

// Every model's sampling defaults: its generation_config.json's (greedy when the file does not ask to sample), then
// --override-generation-config's fields over them (vLLM's order). A request's own fields win; "temperature": 0 is
// greedy. Printed at startup.
server::Sampling generation_defaults(const std::string& snapshot_dir, const Flags& f) {
  server::Sampling s;
  const bool over = !f.override_generation_config.empty();
  try {
    s = server::generation_sampling(generation_config(snapshot_dir));
    if (over) s = server::override_generation(s, nlohmann::json::parse(f.override_generation_config));
  } catch (const nlohmann::json::parse_error& error) {
    throw std::runtime_error(std::string("--override-generation-config is not JSON: ") + error.what());
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(error.what());
  }
  const char* source = over ? "generation_config.json + --override-generation-config" : "generation_config.json";
  if (s.greedy) {
    std::print(stderr, "sampling defaults: greedy ({})\n",
               over ? "no temperature above 0 in generation_config.json or --override-generation-config"
                    : "generation_config.json does not sample");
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

void print_eos(const std::vector<uint32_t>& ids) {
  std::fputc('[', stderr);
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i != 0) std::fputs(", ", stderr);
    std::print(stderr, "{:d}", ids[i]);
  }
  std::fputc(']', stderr);
}

// the prefix cache's pinned system RAM, sized after the model is loaded (so
// "available" already excludes the process's own load) - shared by the Qwen-family and the
// other families' paths. Returns null when the cache is off; sets options.prefix_cache_bytes / prefix_alloc.
// `two_cards`: the context spans both cards. Locked host memory is one card's only: the second card's first
// copy out of it fails with ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY (replica 2026-11-24: every card-1 request; Flash-Next
// tp 2026-11-18), so two-card modes keep plain pinned Host memory, as before the lock.
std::unique_ptr<PinnedAlloc> make_prefix_alloc(l0::Context& context, bool prefix_auto,
                                               uint32_t prefix_cache_gb, server::Options& options, bool two_cards) {
  std::unique_ptr<PinnedAlloc> prefix_alloc;
  const cli::HostMemory host = cli::host_memory();
  std::string prefix_why = "explicit";
  if (prefix_auto) {
    const cli::PrefixCacheChoice c = cli::auto_prefix_cache(host);
    prefix_cache_gb = c.gib;
    prefix_why = c.why;
  } else if (prefix_cache_gb > 0 && host.known && (uint64_t(prefix_cache_gb) << 30) > host.available) {
    std::print(stderr,
               "warning: --prefix-cache-gb {:d} pins more host RAM than is available ({:.0f} GiB);"
               " pinned pages cannot be swapped\n",
               prefix_cache_gb, double(host.available) / double(cli::kGiB));
  }
  if (prefix_cache_gb == 0 && !options.prefix_disk.dir.empty())
    throw std::runtime_error(std::format("--prefix-cache-disk needs the prefix cache in RAM - its entries reach the disk from it and "
                                         "come back through it - and it is off ({}); give --prefix-cache-gb N, or drop "
                                         "--prefix-cache-disk", prefix_why));
  if (prefix_cache_gb > 0) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!two_cards) l0::lock_host_memory(size_t(prefix_cache_gb) << 30);   // locked when RLIMIT_MEMLOCK covers it
    prefix_alloc = std::make_unique<PinnedAlloc>(context, size_t(prefix_cache_gb) << 30);
    options.prefix_cache_bytes = prefix_alloc->size();
    options.prefix_alloc = prefix_alloc.get();
    std::print(stderr, "prefix cache: {:d} GiB pinned system RAM ({}), allocated in {:.0f} ms\n",
               prefix_cache_gb, prefix_why.c_str(),
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count());
    std::print(stderr, "{}", runtime::vram_host_line({{"prefix cache", prefix_alloc->size()}}));
  } else {
    std::print(stderr, "prefix cache: off ({})\n", prefix_why.c_str());
  }
  // The prefix cache is every model's HostLocked allocation (Flash-Next's PLE table and expert mirrors stay plain Host).
  const size_t locked = l0::host_locked_bytes(), swappable = l0::host_unlocked_bytes();
  if (locked > 0)
    std::print(stderr, "host memory: {:.1f} GB locked against swap\n", locked / 1e9);
  if (swappable > 0 && two_cards) {
    std::print(stderr, "host memory: {:.1f} GB can be swapped out under memory pressure (not locked: with two cards the "
                       "second card cannot copy from locked host memory)\n",
               swappable / 1e9);
  } else if (swappable > 0) {
    const size_t limit = l0::memlock_limit();
    std::print(stderr,
               "host memory: {:.1f} GB can be swapped out under memory pressure, and a request then waits while it "
               "comes back from disk: the memlock limit (ulimit -l) is {:d} KiB; to lock it, set it to unlimited "
               "(memlock in /etc/security/limits.d/, LimitMEMLOCK=infinity in a systemd unit) and log in again\n",
               swappable / 1e9, limit / 1024);
  }
  return prefix_alloc;
}

// --parallel tp or replica-tp as resolved (auto may pick either): every layer's sums are split over a pair of cards, so
// tp computes other numbers for the same ids than one card while its entries keep one card's layout - the disk tier
// keys them apart. pp, replica and replica-pp run each layer whole on one card, bit for bit one card's, and share its
// entries.
// --host-experts is not keyed: the CPU route is bit for bit the card's (cpu/expert_q4.h), whichever way auto splits.
void disk_namespace_tp(server::Options& options) {
  if (!options.prefix_disk.dir.empty()) options.prefix_disk.model += " parallel tp";
}

int listen_until_stopped(server::Server& server, const server::Options& options) {
  // Ctrl-C / SIGTERM: every request stops at its next decode step or prompt chunk, then the listener; a second one
  // exits at once.
  const cli::StopOnSignal on_signal([&server](int) { server.stop(); });
  if (g_loading != nullptr) g_loading->stop();
  g_loading = nullptr;
  server::start_update_check();   // a background thread: one line when a newer release is out, else nothing
  const bool listened = server.listen();
  if (!listened)
    throw std::runtime_error("failed to bind http://" + options.host + ":" +
                             std::to_string(options.port));
  return 0;
}

// The round costs are a fixed table (`c`, at every depth; `row_prior` for several requests' rows), not timed: the
// adaptive K and the per-step stop read options.mtp_adaptive.live. A verify row is not bitwise the plain step's (the
// verify lists bind gemm_sm, the 16-row list the matrix engine), so the K a round takes changes the text
// (Qwen3.8-Flash-Next tp: a fixed K of 7 parts from the plain step within 48 ids, K 1 and 3 do not), and a K chosen
// on measured times made two runs of the same build and request part: Qwen4-35B-A3B on one card 2 to 3 of 47 served
// golden, tool-call and depth requests a pair of runs; Qwen3.8-Flash-Next tp with DFlash two cold starts within a
// 48-id answer (the 8-row verify timed at load at 2.09 and 2.48 plain steps). With the table they write the same ids.
// The adapter is any of the serve adapters (they all take set_live_costs).
template <class Adapter>
void fixed_round_costs(std::optional<server::LiveCost>& live, Adapter& adapter, server::Options& options,
                       const server::MtpCost& c, server::RowCost row_prior) {
  live.emplace(std::vector<std::pair<uint32_t, server::MtpCost>>{{server::LiveCost::kFirstDepth, c.padded()}},
               row_prior);
  adapter.set_live_costs(&*live);
  std::print(stderr, "spec: round costs from the model's table (a verify of 2 / 3 / 4 rows {:.2f} / {:.2f} / {:.2f} "
             "plain steps, the draft pass {:.2f} a draft), not timed: a request's ids do not depend on the machine's "
             "timing\n",
             c.verify[1], c.verify[2], c.verify[3], c.draft[0]);
  options.mtp_adaptive.live = [&l = *live](uint32_t pos) { return l.at(pos); };
}

// Qwen4-35B-A3B with the MTP head (`fixed`): its mode's table `c`; every other model or a DFlash drafter
// options.mtp_adaptive.cost. For Qwen4-35B-A3B (whose baseline table was measured at 100% VRAM residency), scale
// verify row costs when routed experts reside in host RAM.
template <class Adapter>
void q4_round_costs(bool fixed, std::optional<server::LiveCost>& live, Adapter& adapter, server::Options& options,
                    const server::MtpCost& c, server::RowCost row_prior) {
  server::MtpCost mc = fixed ? c : options.mtp_adaptive.cost;
  const auto& d = adapter.eng.model().desc;
  if (d.name == "qwen4-35b-a3b") {
    const double hf = adapter.eng.host_expert_fraction();
    if (hf > 0.0) {
      mc = mc.with_host_experts(hf, d.experts, d.top_k);
      row_prior = row_prior.with_host_experts(hf, d.experts, d.top_k);
    }
  }
  fixed_round_costs(live, adapter, options, mc, row_prior);
}

// Drops options.vision when it ends. The tower's device memory is its card context's, and `options` (a serve path's
// parameter, or run()'s own) ends after the path's locals have destroyed that context: a tower freed after
// zeContextDestroy segfaulted b70-serve's exit (stopped with SIGTERM or Ctrl-C). Held as a local after the context.
struct [[nodiscard]] VisionHeld {
  server::Options& options;
  ~VisionHeld() { options.vision.reset(); }
};

// Inkling 2 Mini served - runtime::inkling2::Engine behind cli::inkling2::Inkling2EngineAdapterT: one card, or
// `replica` (a full engine on each card, --max-num-seqs 2, each with its drafter, behind cli::ReplicaEngine), or
// `tp`: runtime::inkling2::TpEngine, every visit's heads and experts split over two cards (one faster request, or the
// context one card cannot hold). Its
// own flags' rules (the drafter is the checkpoint's: --spec auto or off; the int8 cache opt-in; the l0 prompt pass),
// its chat format, EOS and sampling defaults from generation_config.json; the planner's --max-len auto per card.
int serve_inkling(const std::string& path, const Flags& f, server::Options options) {
  namespace ci = cli::inkling2;
  namespace ri = runtime::inkling2;
  using D = model::Inkling2Desc;
  // --deterministic: a verify deep in the cache keeps the row attention (a request's rows alone as beside others)
  ri::Engine::set_deep_lists(!f.deterministic);
  if (f.spec != "auto" && f.spec != "off" && f.spec != "mtp" && f.spec != "dflash")
    throw std::runtime_error("--spec " + f.spec + ": Inkling 2 Mini drafts with the DFlash 2 drafter (dflash, its "
                             "folder from --draft-model or the Hugging Face cache) or the DSpark drafter its checkpoint "
                             "ships (mtp); auto picks DFlash 2 when it is downloaded, else DSpark; off decodes plain");
  if (f.draft_model.given && f.spec != "dflash" && f.spec != "auto")
    throw std::runtime_error("--draft-model names the DFlash 2 drafter: use it with --spec dflash or auto");
  if (f.layers.given) throw std::runtime_error("--layers belongs to Qwen3.8-Flash-Next; Inkling 2 Mini loads every layer");
  if (f.host_experts != runtime::qwen4exp::CpuExperts::Mode::Adaptive)
    throw std::runtime_error("--host-experts: Inkling 2 Mini keeps every expert on the card; drop the flag");
  const runtime::PrefillBackend backend = f.prefill_backend.value;
  // The int8 prompt pass (opt-in) runs on the int8 cache, as b70-decode's.
  const bool int8_pass = backend == runtime::PrefillBackend::L0Int8;
  const auto kv_flag = f.kv_cache.empty() ? runtime::KvCache::Bf16 : cli::parse_kv_cache_arg(f.kv_cache);
  const bool kv8 = cli::int8_pass_kv(backend, true, f.kv_cache, kv_flag) == runtime::KvCache::Int8;
  const uint32_t spec_max = f.spec_max.given ? f.spec_max.value : ci::Inkling2EngineAdapterT<ri::Engine>::kMaxK;
  if (f.spec_max.given && (spec_max == 0 || spec_max > 7))
    throw std::runtime_error("--spec-max " + std::to_string(spec_max) + ": Inkling 2 Mini's drafter verifies 1..7 drafts");
  const uint32_t seqs = f.max_num_seqs.value;
  ci::check_seqs(common::enum_name(f.parallel), seqs, f.spec);

  const std::string snapshot_dir = loader::resolve_snapshot(path);
  // --vision: the checkpoint's tower (model.visual.backbone.*) on card 0, the embedding's, where an image is encoded.
  // Its image processor cuts an image into 40 x 40 pixel tiles at the image's own size and never rescales it, so
  // --vision-max-pixels is the largest image taken (a larger one is refused) and sizes the tower's scratch.
  std::string vision_dir;   // the checkpoint whose tower runs (empty: none, the default)
  if (f.vision_min_pixels.given)
    throw std::runtime_error("--vision-min-pixels: Inkling 2 Mini's image processor cuts 40 x 40 pixel tiles at the "
                             "image's own size and never rescales it, so there is no smallest image; drop the flag");
  if (f.vision == "off" && f.vision_max_pixels.given)
    throw std::runtime_error("--vision-max-pixels sizes the vision tower, which is off: add --vision on");
  if (f.vision != "off") {
    std::string dir;
    try {
      dir = f.vision == "on" ? snapshot_dir : loader::resolve_snapshot(f.vision);
    } catch (const std::exception& error) {
      throw std::runtime_error("--vision " + f.vision + ": " + error.what());
    }
    if (!runtime::vision::has_inkling_vision(dir))
      throw std::runtime_error("--vision " + f.vision + ": " + dir + " holds no vision tower " +
                               "(model.visual.backbone.*); give --vision Inkling 2 Mini's release " +
                               "(thinkingmachines/Inkling-2-Mini), which does");
    cli::InklingVisionSide::check_width("--vision " + f.vision, dir);   // its rows are the model's embedding rows
    vision_dir = dir;
    // an image's cached tokens are keyed by its patches' digest, not by the tower that encoded them: the tower is named
    // by its path and its files (as the model's own part of the namespace)
    if (!options.prefix_disk.dir.empty())
      options.prefix_disk.model += " vision " + std::filesystem::weakly_canonical(vision_dir).string() +
                                   std::format(" files {:016x}", server::disk_snapshot_hash(vision_dir));
  }
  // kept off card 0 by every plan below
  const size_t vision_bytes =
      vision_dir.empty() ? 0 : cli::InklingVisionSide::planned_bytes(vision_dir, f.vision_max_pixels.value);
  // The DFlash 2 drafter: --draft-model, else the Hugging Face cache's copy - our packed int4 export when it is
  // downloaded, else the bf16 release. --spec auto takes it in every mode; DSpark (the checkpoint's own) otherwise.
  std::string dflash_dir;
  if (f.spec == "dflash" || f.spec == "auto") {
    if (f.draft_model.given) {
      dflash_dir = loader::resolve_snapshot(f.draft_model.value);
    } else {
      for (const char* repo : {ci::kDflashInt4Repo, ci::kDflashRepo}) {
        try {
          dflash_dir = loader::resolve_snapshot(repo);
          break;
        } catch (const std::runtime_error&) {
        }
      }
      if (dflash_dir.empty() && f.spec == "dflash")
        throw std::runtime_error("--spec dflash needs the DFlash 2 drafter: hf download " + std::string(ci::kDflashInt4Repo));
    }
  }
  const loader::Inkling2Checkpoint checkpoint(snapshot_dir, dflash_dir);
  const D& desc = checkpoint.desc();

  const char* drafter = !checkpoint.dflash() ? "DSpark" :
      checkpoint.layout().draft_format == loader::DraftFormat::Int4G64 ? "DFlash 2 (packed int4 g64)" :
                                                                        "DFlash 2 (int8 at load)";
  cli::MaxLenArg length = cli::parse_max_len(f.max_len);
  cli::check_before_load(length, D::trained_max_len, false);
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  const uint32_t asked_chunk = cli::prefill_chunk_asked(f.prefill_chunk);
  if (asked_chunk > ri::kPrefillRowsMax)
    throw std::runtime_error("--prefill-chunk " + std::to_string(asked_chunk) + ": Inkling's prompt pass takes at most " +
                             std::to_string(ri::kPrefillRowsMax) + " rows");
  const uint32_t chunk = asked_chunk ? asked_chunk : ri::kPrefillRows;
  const std::vector<uint32_t> eos = eos_ids(snapshot_dir);
  const server::Sampling defaults = generation_defaults(snapshot_dir, f);
  TokAdapter tokenizer(snapshot_dir + "tokenizer.json");
  if (tokenizer.vocab_used() != D::vocab_used)
    throw std::runtime_error("tokenizer.json defines " + std::to_string(tokenizer.vocab_used()) + " ids; Inkling 2 Mini's "
                             "head has " + std::to_string(D::vocab_used) + " live rows - not this model's tokenizer");
  TemplateAdapter chat_template(snapshot_dir);
  const cli::Hardware hw = cli::hardware_gate();
  // --parallel auto with several requests: replica on two cards (and on four for two requests: replica-tp's pairs
  // take two or more each); one card takes up to kMaxSeqs
  const bool pairs =
      f.parallel == cli::Parallel::ReplicaTp || (f.parallel == cli::Parallel::Auto && seqs >= 3 && hw.cards == 4);
  if (pairs && f.parallel == cli::Parallel::Auto)
    std::print(stderr, "parallel: auto -> replica-tp (four cards: two tp pairs, {:d} requests)\n", seqs);
  if (pairs) {
    if (hw.cards != 4)
      throw std::runtime_error("--parallel replica-tp runs two pairs of cards and needs four GPUs; " +
                               std::to_string(hw.cards) + " usable - --parallel auto picks the mode for them");
    if (seqs > 2 * ri::kMaxTpSeqs)
      throw std::runtime_error("--max-num-seqs " + std::to_string(seqs) + ": --parallel replica-tp serves at most " +
                               std::to_string(2 * ri::kMaxTpSeqs) + " requests at once (" +
                               std::to_string(ri::kMaxTpSeqs) + " a pair)");
    ci::check_seqs("tp", cli::per_pair_requests(seqs, 2), f.spec);
  }
  const uint32_t pair_seqs = cli::per_pair_requests(seqs, 2);   // a pair's requests under replica-tp
  const bool replica = f.parallel == cli::Parallel::Replica ||
                       (f.parallel == cli::Parallel::Auto && seqs >= 2 && hw.cards >= 2 && !pairs);
  if (!replica && f.parallel != cli::Parallel::Tp && !pairs) ci::check_seqs("1", seqs, f.spec);
  if (replica) ci::check_seqs("replica", seqs, f.spec);   // --parallel auto too
  if (replica) cli::require_two_devices_for_replica(hw.cards);
  bool tp = f.parallel == cli::Parallel::Tp;
  if (replica && f.parallel == cli::Parallel::Auto)
    std::print(stderr, "parallel: auto -> replica (two cards, {})\n",
               seqs == 2 ? std::string("one request a card") : std::to_string(seqs) + " requests");
  // several requests on a card draft with the DFlash 2 drafter or none: --spec auto without it decodes plain and says
  // how to get it
  const bool several = replica ? seqs > 2 : pairs ? pair_seqs > 1 : seqs > 1;
  // tp: the drafter's row-step commit holds kDraftSeqs requests (check_seqs refuses --spec dflash above it)
  const bool tp_wide =
      (f.parallel == cli::Parallel::Tp && seqs > ri::kDraftSeqs) || (pairs && pair_seqs > ri::kDraftSeqs);
  const bool draft = f.spec != "off" && checkpoint.has_drafter() && (!several || checkpoint.dflash()) && !tp_wide;
  if (f.spec != "off" && tp_wide && checkpoint.has_drafter())
    std::print(stderr, "spec: off - under --parallel tp the DFlash 2 drafter serves up to {:d} requests at once\n",
               ri::kDraftSeqs);
  else if (f.spec != "off" && !draft && checkpoint.has_drafter())
    std::print(stderr, "spec: off - several requests draft with the DFlash 2 drafter; to serve it: hf download {}\n",
               ci::kDflashInt4Repo);
  else if (f.spec != "off" && !draft)
    std::print(stderr, "spec: off - this checkpoint has no mtp.safetensors (its drafter)\n");
  // The one-card plan (the planner's, b70-decode --plan's); replica plans it on each card.
  const auto plan = [&](size_t capacity, size_t vision) {
    return ci::served_max_len(desc, checkpoint.layout(), capacity, reserve, length, draft, chunk, kv8, int8_pass,
                              vision);
  };
  // The vision side: Inkling's tower on card 0 once its engine is built, in the VRAM every plan kept for it; every
  // serve path below takes its images through options.vision (replica: card 1's requests too - the features cross
  // in host memory).
  const auto load_vision = [&](l0::Context& card) -> VisionHeld {
    if (vision_dir.empty()) return {options};
    const auto t0 = std::chrono::steady_clock::now();
    const std::string pad_token = cli::InklingVisionSide::config(vision_dir).image_token;
    const std::optional<uint32_t> pad = tokenizer.t.token_to_id(pad_token);
    if (!pad) throw std::runtime_error("tokenizer.json has no " + pad_token + ", the image token the processor names");
    auto side = std::make_shared<cli::InklingVisionSide>(card, vision_dir, *pad, f.vision_max_pixels.value);
    std::print(stderr, "vision: the tower on card 0 ({:.2f} GB) in {:.0f} ms; images up to {:d} tiles of 40 x 40 "
               "pixels, from {}\n", double(side->device_bytes()) / 1e9,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
               cli::InklingVisionSide::max_tokens(side->processor(), f.vision_max_pixels.value), vision_dir.c_str());
    cli::warn_without_webp();
    options.vision = std::move(side);
    return {options};
  };

  options.chat_format = server::ChatFormat::inkling();
  options.eos_ids = eos;
  options.sampling_defaults = defaults;
  // The adaptive K's costs by depth (the drafter's full layer and the full visits read every position): one card's
  // (each card's under replica), tp's under tp.
  const auto set_depth_costs = [&](std::span<const ri::DepthCost> table) {
    options.mtp_adaptive.by_depth.clear();
    for (const auto& d : table) {
      server::MtpCost c;
      c.verify.assign(d.cost.verify.begin(), d.cost.verify.end());
      c.draft.assign(ri::DraftWindow::kMaxDrafts, d.cost.draft);
      options.mtp_adaptive.by_depth.emplace_back(d.depth, c);
    }
  };
  // The round's costs are the table's by depth, not timed (as fixed_round_costs: a K chosen on measured times would
  // make a request's ids depend on the machine's timing); the adaptive K and the DFlash 2 stop read them.
  const auto table_round_costs = [&](std::optional<server::LiveCost>& live, auto& adapter) {
    live.emplace(options.mtp_adaptive.by_depth);
    adapter.set_live_costs(&*live);
    options.mtp_adaptive.live = [&l = *live](uint32_t pos) { return l.at(pos); };
  };
  if (draft) {   // the server's adaptive K over Inkling's measured verify rows and draft pass
    set_depth_costs(checkpoint.dflash() ? std::span<const ri::DepthCost>(ri::kOneCardDflashCosts) : ri::kOneCardCosts);
    options.mtp_auto = true;
    options.mtp_adaptive.max_k = spec_max;
    options.mtp_adaptive.cost = checkpoint.dflash() ? server::MtpCost::inkling_dflash2() : server::MtpCost::inkling_dspark();
    // A verify row costs more than on Qwen3.8 (a one-draft probe 1.42 plain steps): at K 0 a rejected probe
    // doubles the gap to the next (4 .. 128 plain steps), a kept one keeps it short.
    options.mtp_adaptive.probe_max = 128;
    options.mtp_adaptive.probe_backoff = true;
    options.spec_dflash_lookup = true;   // prompt lookup inside the drafter (each card under replica)
  }
  const bool prefix_auto = f.prefix_cache_gb == "auto";
  const uint32_t prefix_gb = prefix_auto ? 0 : cli::flags::parse_u32("--prefix-cache-gb", f.prefix_cache_gb);

  l0::Context d0(cli::active_pair[0]);
  // --parallel auto: one card when the asked context fits it, else tp (one request on two cards).
  if (f.parallel == cli::Parallel::Auto && !replica && !length.is_auto && hw.cards >= 2) {
    try {
      (void)plan(d0.memory_bytes(), vision_bytes);
    } catch (const std::runtime_error&) {
      tp = true;
      std::print(stderr, "parallel: auto -> tp (the context does not fit one card)\n");
    }
  }
  // tp: one request (or several on the cards' KV page pools) on two cards.
  const auto two_cards = [&]<class E>(std::type_identity<E>) {
    disk_namespace_tp(options);
    if (draft)
      options.mtp_adaptive.cost =
          checkpoint.dflash() ? server::MtpCost::inkling_dflash2_tp() : server::MtpCost::inkling_dspark_tp();
    cli::require_two_devices_for_tp(hw.cards);
    l0::Context c1(d0, cli::active_pair[1]);
    // tp plans 4,096-row chunks and takes ri::TpEngine::chunk_rows of each prompt.
    const size_t capacity = std::min(d0.memory_bytes(), c1.memory_bytes());
    const uint32_t fits = ri::tp_max_len_that_fits(desc, checkpoint.layout(), capacity, reserve, draft,
                                                   chunk, kv8, int8_pass, vision_bytes);
    if (seqs > 1) {   // several requests on the cards' KV page pools, both cards' alike
      const auto pool = ci::served_tp_pool(desc, checkpoint.layout(), capacity, reserve, length, seqs, draft,
                                           chunk, kv8, int8_pass, vision_bytes);
      const std::unique_ptr<PinnedAlloc> prefix_alloc =
          make_prefix_alloc(d0, prefix_auto, prefix_gb, options, /*two_cards=*/true);
      const bool hooked = options.prefix_cache_bytes != 0;
      const auto t_load = std::chrono::steady_clock::now();
      if (draft)
        set_depth_costs(checkpoint.dflash() ? std::span<const ri::DepthCost>(ri::kTpDflashCosts)
                                            : std::span<const ri::DepthCost>(ri::kTpCosts));
      ri::TpEngine engine(d0, c1, checkpoint, pool, draft, chunk, kv8, int8_pass);
      const VisionHeld vision_held = load_vision(d0);
      for (uint32_t i = 0; i < 2; ++i)
        std::print(stderr, "{}\n", runtime::format_memory(i ? "card 1" : "card 0", engine.memory(i),
                                                           i ? c1.memory_bytes() : d0.memory_bytes()));
      std::print(stderr, "kv pool: {:d} pages of {:d} ({:d} tokens; each card its heads of them) shared by {:d} "
                 "requests; one request up to {:d}{}\n", pool.pages, runtime::kKvPage, pool.positions(), seqs,
                 pool.cap, length.is_auto ? "" : " (--max-len)");
      std::print(stderr, "load: {:.1f} s (tp, two cards)\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count());
      if (draft)
        std::print(stderr, "spec: {} on both cards, up to {:d} drafts a step (the K a request's acceptance picks); "
                   "prompt lookup inside it on; several requests draft {}\n", drafter, spec_max,
                   engine.batched_draft() ? "in one pass" : "one after another");
      cli::InklingTpSlotsEngine slots(engine, D::vocab_used, draft ? spec_max : 0, options.spec_dflash_lookup,
                                      hooked, ri::kRows, draft);
      std::optional<server::LiveCost> live;
      if (draft) {
        table_round_costs(live, slots.adapter(0));
        slots.set_live_costs(&*live);
      }
      g_in_place.spec = draft ? "auto" : "off";
      g_in_place.spec_auto = true;
      g_in_place.spec_max = spec_max;
      g_in_place.host_experts_why = "Inkling 2 Mini keeps every expert on the cards";
      {
        cli::InPlace in = g_in_place;
        in.set_proposer = [&slots](uint32_t k, bool on) { slots.set_spec(on ? k : 0); };
        options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
      }
      options.parallel_desc = "tp - every layer split over two cards, " + std::to_string(seqs) +
                              " requests on one KV page pool";
      server::Server server({tokenizer, chat_template, slots.adapter(0)}, options, &slots);
      std::print(stderr, "b70-serve: {} on http://{}:{:d}, Inkling 2 Mini ({} chat format), --parallel tp: two cards, "
                 "{:d} requests at once, one up to {:d}, eos ", options.served_model.c_str(), options.host.c_str(),
                 options.port, options.chat_format.name(), seqs, pool.cap);
      print_eos(eos);
      std::print(stderr, ", prefill {} (chunk {:d}, two chunks in flight), spec {}{}, kv cache {}\n",
                 int8_pass ? "l0-int8" : "l0", chunk, draft ? drafter : "off",
                 draft ? " on both cards" : "", kv8 ? "int8 (the full-attention visits)" : "bf16");
      return listen_until_stopped(server, options);
    }
    const uint32_t len = length.is_auto ? fits : length.value;
    const uint32_t pp_chunk = chunk;
    if (len == 0 || len > fits)
      throw std::runtime_error("Inkling 2 Mini does not fit two cards at --max-len " + std::to_string(length.value) +
                               " with the " + (kv8 ? "int8" : "bf16") + " KV cache. Use --max-len auto or at most " +
                               std::to_string(fits) + (kv8 ? "." : ", or add --kv-cache int8.") +
                               ci::tower_note(vision_bytes));
    const auto t_load = std::chrono::steady_clock::now();
    if (draft)
      set_depth_costs(checkpoint.dflash() ? std::span<const ri::DepthCost>(ri::kTpDflashCosts)
                                          : std::span<const ri::DepthCost>(ri::kTpCosts));
    E engine(d0, c1, checkpoint, len, draft, pp_chunk, kv8, int8_pass);
    const VisionHeld vision_held = load_vision(d0);
    for (uint32_t i = 0; i < 2; ++i)
      std::print(stderr, "{}\n", runtime::format_memory(i ? "card 1" : "card 0", engine.memory(i),
                                                         i ? c1.memory_bytes() : d0.memory_bytes()));
    std::print(stderr, "load: {:.1f} s (tp, two cards)\n",
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count());
    if (draft)
      std::print(stderr, "spec: {} on both cards, up to {:d} drafts a step (the K a request's acceptance picks); prompt "
                 "lookup inside it on\n", drafter, spec_max);
    ci::Inkling2EngineAdapterT<E> adapter(engine, D::vocab_used, pp_chunk, draft ? spec_max : 0,
                                          options.spec_dflash_lookup);
    std::optional<server::LiveCost> live;
    if (draft) table_round_costs(live, adapter);
    const std::unique_ptr<PinnedAlloc> prefix_alloc =
        make_prefix_alloc(d0, prefix_auto, prefix_gb, options, /*two_cards=*/true);
    g_in_place.spec = draft ? "auto" : "off";
    g_in_place.spec_auto = true;
    g_in_place.spec_max = spec_max;
    g_in_place.host_experts_why = "Inkling 2 Mini keeps every expert on the cards";
    {
      cli::InPlace in = g_in_place;
      in.set_proposer = [&adapter](uint32_t k, bool on) { adapter.set_spec(on ? k : 0, true); };
      options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
    }
    options.parallel_desc = "tp - every layer split over two cards";
    server::Server server({tokenizer, chat_template, adapter}, options);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, Inkling 2 Mini ({} chat format), --parallel tp: two cards, "
               "max_len {:d}, eos ", options.served_model.c_str(), options.host.c_str(), options.port,
               options.chat_format.name(), len);
    print_eos(eos);
    std::print(stderr, ", prefill {} (chunk {:d}, two chunks in flight), spec {}{}, kv cache {}\n",
               int8_pass ? "l0-int8" : "l0", pp_chunk, draft ? drafter : "off",
               draft ? " on both cards" : "", kv8 ? "int8 (the full-attention visits)" : "bf16");
    return listen_until_stopped(server, options);
  };
  if (pairs) {   // two tp pairs behind the replica engine: each pair its own engine over the one checkpoint
    disk_namespace_tp(options);
    std::vector<std::unique_ptr<l0::Context>> views;
    std::vector<std::array<l0::Context*, 2>> ctx;
    size_t capacity = d0.memory_bytes();
    for (const cli::CardPair& p : hw.pairs) {
      l0::Context* first = ctx.empty() ? &d0 : views.emplace_back(std::make_unique<l0::Context>(d0, p[0])).get();
      l0::Context* second = views.emplace_back(std::make_unique<l0::Context>(d0, p[1])).get();
      capacity = std::min({capacity, first->memory_bytes(), second->memory_bytes()});
      ctx.push_back({first, second});
    }
    // one pool shape for both pairs, so each keeps the tower's bytes off its first card (the tower is d0's)
    const auto pool = ci::served_tp_pool(desc, checkpoint.layout(), capacity, reserve, length, pair_seqs, draft,
                                         chunk, kv8, int8_pass, vision_bytes);
    const std::unique_ptr<PinnedAlloc> prefix_alloc =
        make_prefix_alloc(d0, prefix_auto, prefix_gb, options, /*two_cards=*/true);
    const bool hooked = options.prefix_cache_bytes != 0;
    if (draft) {
      options.mtp_adaptive.cost =
          checkpoint.dflash() ? server::MtpCost::inkling_dflash2_tp() : server::MtpCost::inkling_dspark_tp();
      set_depth_costs(checkpoint.dflash() ? std::span<const ri::DepthCost>(ri::kTpDflashCosts)
                                          : std::span<const ri::DepthCost>(ri::kTpCosts));
    }
    std::vector<std::unique_ptr<ri::TpEngine>> engines;
    std::vector<std::unique_ptr<cli::InklingTpSlotsEngine>> slots;
    std::vector<cli::ReplicaEngine::Card> cards;
    for (uint32_t g = 0; g < ctx.size(); ++g) {
      std::print(stderr, "pair {:d} (cards {:d} and {:d}):\n", g, hw.pairs[g][0], hw.pairs[g][1]);
      engines.push_back(std::make_unique<ri::TpEngine>(*ctx[g][0], *ctx[g][1], checkpoint, pool, draft, chunk,
                                                       kv8, int8_pass));
      for (uint32_t i = 0; i < 2; ++i)
        std::print(stderr, "{}\n", runtime::format_memory(i ? "card 1" : "card 0", engines[g]->memory(i),
                                                           ctx[g][i]->memory_bytes()));
      slots.push_back(std::make_unique<cli::InklingTpSlotsEngine>(*engines[g], D::vocab_used, draft ? spec_max : 0,
                                                                  options.spec_dflash_lookup, hooked, ri::kRows, draft));
      cards.push_back({nullptr, chunk, slots.back().get()});
    }
    const VisionHeld vision_held = load_vision(d0);
    cli::ReplicaEngine router(cards, hooked, /*wide_stride=*/true, std::nullopt, uint32_t(ctx.size()));
    std::optional<server::LiveCost> live;
    if (draft) {
      table_round_costs(live, slots[0]->adapter(0));
      for (auto& sl : slots) sl->set_live_costs(&*live);
    }
    g_in_place.spec = draft ? "auto" : "off";
    g_in_place.spec_auto = true;
    g_in_place.spec_max = spec_max;
    g_in_place.host_experts_why = "Inkling 2 Mini keeps every expert on the cards";
    {
      cli::InPlace in = g_in_place;
      in.set_proposer = [&slots](uint32_t k, bool on) {
        for (auto& sl : slots) sl->set_spec(on ? k : 0);
      };
      options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
    }
    options.parallel_desc = "replica-tp - " + std::to_string(ctx.size()) + " pairs of cards, each tp, " +
                            std::to_string(pair_seqs) + " request" + (pair_seqs > 1 ? "s" : "") + " a pair";
    server::Server server({tokenizer, chat_template, slots[0]->adapter(0)}, options, &router);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, Inkling 2 Mini ({} chat format), --parallel replica-tp: {:d} "
               "pairs, {:d} request(s) a pair, one up to {:d}, eos ", options.served_model.c_str(), options.host.c_str(),
               options.port, options.chat_format.name(), ctx.size(), pair_seqs, pool.cap);
    print_eos(eos);
    std::print(stderr, ", prefill {} (chunk {:d}), spec {}{}, kv cache {}\n", int8_pass ? "l0-int8" : "l0",
               chunk, draft ? drafter : "off", draft ? " on each pair" : "", kv8 ? "int8 (the full-attention visits)" : "bf16");
    return listen_until_stopped(server, options);
  }
  if (tp) return two_cards(std::type_identity<ri::TpEngine>{});
  std::unique_ptr<l0::Context> d1 = replica ? std::make_unique<l0::Context>(d0, cli::active_pair[1]) : nullptr;
  std::vector<l0::Context*> ctx{&d0};
  if (d1) ctx.push_back(d1.get());
  // the requests a card serves: one card all of them; replica card 0 the odd one (one request a card at N = 2)
  std::vector<uint32_t> per_card{seqs};
  if (replica) per_card = {std::max(1u, (seqs + 1) / 2), std::max(1u, seqs / 2)};
  const std::unique_ptr<PinnedAlloc> prefix_alloc = make_prefix_alloc(d0, prefix_auto, prefix_gb, options, replica);
  const bool hooked = options.prefix_cache_bytes != 0;
  std::vector<std::unique_ptr<ri::Engine>> engines;
  std::vector<uint32_t> lens;
  std::vector<std::string> pools;   // a card's pool line (several requests), or empty
  const auto t_load = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < ctx.size(); ++i) {
    l0::Context& c = *ctx[i];
    const char* name = replica ? (i ? "card 1" : "card 0") : "card";
    if (per_card[i] > 1) {   // several requests on the card's KV page pool
      const auto pool = ci::served_pool(desc, checkpoint.layout(), c.memory_bytes(), reserve, length, per_card[i], draft,
                                        chunk, kv8, int8_pass, i == 0 ? vision_bytes : 0);
      engines.push_back(std::make_unique<ri::Engine>(c, checkpoint, pool, draft, chunk, kv8, int8_pass));
      lens.push_back(pool.cap);
      std::print(stderr, "{}\n", runtime::format_memory(name, ri::pool_sizes(desc, checkpoint.layout(), pool, draft, chunk,
                                                                            kv8, int8_pass).memory(),
                                                        c.memory_bytes()));
      pools.push_back(std::format("kv pool{}: {:d} pages of {:d} ({:d} tokens) shared by {:d} requests; one request up "
                                  "to {:d}{}", replica ? std::string(" (") + name + ")" : std::string(), pool.pages,
                                  runtime::kKvPage, pool.positions(), per_card[i], pool.cap,
                                  length.is_auto ? "" : " (--max-len)"));
      std::print(stderr, "{}\n", pools.back());
      continue;
    }
    const uint32_t len = plan(c.memory_bytes(), i == 0 ? vision_bytes : 0);   // the tower is card 0's
    engines.push_back(std::make_unique<ri::Engine>(c, checkpoint, len, draft, chunk, kv8, int8_pass));
    lens.push_back(len);
    pools.emplace_back();
    const auto m = ri::sizes(desc, checkpoint.layout(), len, draft, chunk, kv8, int8_pass).memory();
    std::print(stderr, "{}\n", runtime::format_memory(name, m, c.memory_bytes()));
  }
  std::print(stderr, "load: {:.1f} s ({} engine{})\n",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count(), engines.size(),
             engines.size() > 1 ? "s" : "");
  const VisionHeld vision_held = load_vision(d0);
  if (draft) {
    const size_t capacity = d0.memory_bytes();
    const uint32_t without = std::min(D::trained_max_len,
                                      ri::max_len_that_fits(desc, checkpoint.layout(), capacity, reserve + vision_bytes,
                                                            false, chunk, kv8, int8_pass));
    const size_t vram = ri::sizes(desc, checkpoint.layout(), lens[0], true, chunk, kv8, int8_pass).memory().drafter;
    std::print(stderr, "spec: {}, up to {:d} drafts a step (the K a request's acceptance picks), {:.2f} GB of card "
               "memory{}; prompt lookup inside it on{}\n",
               checkpoint.dflash() ? std::format("{} from {}", drafter, dflash_dir) : std::string(drafter),
               spec_max, vram / 1e9,
               length.is_auto && without > lens[0] && pools[0].empty()
                   ? std::format(", {:d} positions of context ({:d} without it)", lens[0], without)
                   : std::string(),
               engines[0]->slots() > 1 ? (engines[0]->batched_draft() ? "; several requests draft in one pass"
                                                                     : "; several requests draft one after another")
                                       : "");
  }
  using Adapter = ci::Inkling2EngineAdapterT<ri::Engine>;
  std::vector<std::unique_ptr<Adapter>> adapters;   // a card with one request
  std::vector<std::unique_ptr<cli::InklingSlotsEngine>> slots_engines;   // a card with several
  for (auto& e : engines) {
    if (e->slots() > 1)
      slots_engines.push_back(std::make_unique<cli::InklingSlotsEngine>(
          *e, D::vocab_used, draft ? spec_max : 0, options.spec_dflash_lookup, hooked, ri::kRows, draft));
    else
      adapters.push_back(std::make_unique<Adapter>(*e, D::vocab_used, chunk, draft ? spec_max : 0,
                                                   options.spec_dflash_lookup));
  }
  std::optional<server::LiveCost> live;   // the round costs: the table, not timed
  if (draft) {
    table_round_costs(live, adapters.empty() ? slots_engines[0]->adapter(0) : *adapters[0]);
    for (auto& a : adapters) a->set_live_costs(&*live);
    for (auto& s : slots_engines) s->set_live_costs(&*live);
  }
  g_in_place.spec = draft ? "auto" : "off";
  g_in_place.spec_auto = true;
  g_in_place.spec_max = spec_max;
  g_in_place.host_experts_why = "Inkling 2 Mini keeps every expert on the card";
  {
    cli::InPlace in = g_in_place;
    in.set_proposer = [&adapters, &slots_engines](uint32_t k, bool on) {
      for (auto& a : adapters) a->set_spec(on ? k : 0, true);
      for (auto& s : slots_engines) s->set_spec(on ? k : 0);
    };
    options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
  }
  const char* kv = kv8 ? "int8 (the full-attention visits)" : "bf16";
  if (!replica && slots_engines.empty()) {
    options.parallel_desc = "1 card";
    server::Server server({tokenizer, chat_template, *adapters[0]}, options);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, Inkling 2 Mini ({} chat format), 1 card, max_len {:d}, eos ",
               options.served_model.c_str(), options.host.c_str(), options.port, options.chat_format.name(), lens[0]);
    print_eos(eos);
    std::print(stderr, ", prefill {} (chunk {:d}), spec {}, kv cache {}\n", int8_pass ? "l0-int8" : "l0", chunk,
               draft ? drafter : "off", kv);
    return listen_until_stopped(server, options);
  }
  if (!replica) {   // one card, several requests on its KV page pool
    cli::InklingSlotsEngine& slots = *slots_engines[0];
    options.parallel_desc = "1 card, " + std::to_string(seqs) + " requests on one KV page pool";
    server::Server server({tokenizer, chat_template, slots.adapter(0)}, options, &slots);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, Inkling 2 Mini ({} chat format), 1 card: {:d} requests at "
               "once, one up to {:d}, eos ", options.served_model.c_str(), options.host.c_str(), options.port,
               options.chat_format.name(), seqs, lens[0]);
    print_eos(eos);
    std::print(stderr, ", prefill {} (chunk {:d}), spec {}, kv cache {}\n", int8_pass ? "l0-int8" : "l0", chunk,
               draft ? drafter : "off", kv);
    return listen_until_stopped(server, options);
  }
  std::vector<cli::ReplicaEngine::Card> cards;
  server::EngineIface* first = nullptr;
  for (size_t i = 0, a = 0, b = 0; i < engines.size(); ++i) {
    if (engines[i]->slots() > 1) {
      cards.push_back({nullptr, chunk, slots_engines[b].get(), 0});
      if (!first) first = &slots_engines[b]->adapter(0);
      ++b;
    } else {
      cards.push_back({adapters[a].get(), chunk, nullptr, 0});
      if (!first) first = adapters[a].get();
      ++a;
    }
  }
  cli::ReplicaEngine engine(cards, hooked, /*wide_stride=*/true);
  options.parallel_desc = "replica - one copy of the model per card, " + std::to_string(seqs) + " requests at once";
  server::Server server({tokenizer, chat_template, *first}, options, &engine);
  std::print(stderr, "b70-serve: {} on http://{}:{:d}, Inkling 2 Mini ({} chat format), --parallel replica: {:d} requests "
             "at once ({:d} / {:d} a card), max_len {:d} / {:d}, eos ", options.served_model.c_str(),
             options.host.c_str(), options.port, options.chat_format.name(), seqs, per_card[0], per_card[1], lens[0],
             lens[1]);
  print_eos(eos);
  std::print(stderr, ", prefill {} (chunk {:d}), spec {}{}, kv cache {}\n", int8_pass ? "l0-int8" : "l0", chunk,
             draft ? drafter : "off", draft ? " on each card" : "", kv);
  return listen_until_stopped(server, options);
}

// --host-experts in place (one card and tp): switchable when the engine built the CPU route; otherwise why not.
void host_experts_switch(cli::InPlace& in, runtime::qwen4exp::CpuExperts* cpu,
                         runtime::qwen4exp::CpuExperts::Mode started) {
  if (cpu)
    in.set_host_experts = [cpu](const std::string& v) { cpu->set_mode(cli::qwen4exp::host_experts_mode(v)); };
  else
    in.host_experts_why = started == runtime::qwen4exp::CpuExperts::Mode::Off
                              ? "needs a restart: the server started with --host-experts gpu, which builds no CPU "
                                "route; start it with auto or cpu to switch"
                              : "every expert of this model sits on the cards: nothing is read from host memory";
}

// Qwen3.8-Flash-Next served (two cards only: tp, or replica-tp's pairs) and the Qwen4 family -
// runtime::qwen4exp::Qwen4ExpEngine (one card or two: the decode and prefill pieces) behind
// cli::pp::PipelineEngineAdapterT (EngineAdapter's logic
// over the engine's host calls: greedy and sampled steps, prefix cache over the engine's snapshots,
// MTP - draft / verify / commit - and lookup through the same verify lists), the Qwen family's request path
// (cli::qwen4exp::chat_options: ChatFormat Qwen, or Qwen4 for Qwen4-35B-A3B / Qwen4-27B - config.json's model_type;
// EOS [248046, 248044]; generation_config.json's sampling).
// b70-decode's flow (cli/qwen4exp_decode.h run_decode): the refusals before the device (cli::qwen4exp::check_serve),
// the served tokenizer.json held to the original's (check_tokenizer), both cards in one context with peer access, the
// layers, placement and max_len planned before the load with the prefill scratch and (--spec mtp / --spec) the head,
// each layer loaded straight onto its device.
// Several Qwen3.8-Flash-Next requests (one card or tp, one engine): their KV page pool as the scheduler sees it - one pool for
// every request, a request's pages taken on its own thread. A step takes kWideRows positions past what the scheduler
// asks: the request's adapter may verify a prompt-lookup run in the 16-row list, so no step needs a page the scheduler
// has not taken (with none free the request ends with "length", not a failed step).
// `first`: the scheduler's card of the engine's request 0 (replica: the second engine's requests follow the first's).
template <class E>
cli::ReplicaEngine::SharedPool q4_shared_pool(E& engine, uint32_t first = 0) {
  return {[&engine] { return engine.kv_pool_pages(); }, [&engine] { return engine.pages_free(); },
          [&engine, first](uint32_t r) { return engine.pages_held(r - first); },
          [&engine](uint32_t upto) {
            return engine.take_pages(std::min(upto + runtime::qwen4exp::kWideRows, engine.max_len()));
          },
          [&engine] { return engine.borrow_pages(); }, [&engine] { return engine.give_back_pages(); },
          [&engine] { return engine.pages_borrowed(); }, [&engine] { return engine.pool_ceiling(); },
          [&engine, first](uint32_t r) { return engine.pages_in_last(r - first); }};
}

// The startup line's KV page pool: its pages, and the most it grows to into the expert cache where it does.
template <class E>
std::string q4_pool_text(E& engine) {
  const uint32_t n = engine.kv_pool_pages(), top = engine.pool_ceiling();
  return top > n ? std::format("{:d} KV pages (up to {:d} borrowed from the expert cache)", n, top)
                 : std::format("{:d} KV pages", n);
}

// Prompt lookup inside MTP on Qwen3.8-Flash-Next (every mode), its runs longer than the head's K in the 16-row verify
// list, where the engine has it.
void q4_mtp_lookup(server::Options& options, bool on, uint32_t k) {
  options.spec_mtp_lookup = on;
  if (on)
    std::print(stderr,
               "spec mtp: prompt lookup inside MTP - ENTER a match of >= {:d} ids, STAY while a verify keeps >= {:d} (and "
               "a match of >= {:d} remains); runs longer than K {:d} take up to {:d} drafts in one {:d}-row verify; a lookup "
               "verify only where it expects more ids a plain step than the head's round (each one's acceptance, the "
               "measured costs)\n",
               server::LookupInDFlash::kEnterMatch, server::LookupInDFlash::kStayAccepted,
               server::LookupInDFlash::kStayMatch, k, runtime::qwen4exp::kWideK, runtime::qwen4exp::kWideRows);
}

void q4_dflash_lookup(server::Options& options, bool on) {
  if (on && !options.spec_mtp_lookup) options.spec_dflash_lookup = true;
}

struct Qwen4ExpFiles {
  Qwen4ExpFiles(const std::string& snapshot, const cli::qwen4exp::DecodeArgs& a)
      : eos(eos_ids(snapshot)), model_type(loader::model_type_of(loader::read_json(snapshot + "config.json"))),
        full(cli::qwen4exp::checkpoint_desc(snapshot, a.kv8, a.pf_int8())),
        tokenizer(snapshot + "tokenizer.json"),
        chat_template(server::ChatFormat::for_model_type(model_type).kind == server::ChatFormat::Kind::Qwen4
                          ? std::unique_ptr<server::TemplateIface>(std::make_unique<NoTemplate>())
                          : std::make_unique<TemplateAdapter>(snapshot)) {
    cli::qwen4exp::check_checkpoint_args(a, full);
    if (full.has_ple()) ple.emplace(loader::q4_ple_dir(snapshot));
  }

  std::vector<uint32_t> eos;
  std::string model_type;   // config.json's: the chat format (cli::qwen4exp::chat_options)
  model::Qwen4ExpDesc full;
  TokAdapter tokenizer;
  std::unique_ptr<server::TemplateIface> chat_template;   // none for Qwen4 (NoTemplate)
  std::optional<loader::Q4PleHost> ple;   // empty: a model without a PLE layer
};

using cli::QwenVision;

// The token an image's rows replace in the prompt: config.json's image_token_id - the served model's (`snapshot_dir`),
// or, in a text-only export whose config names none, that of the checkpoint whose tower runs (`vision_dir`: the same
// model's release, check_width holds it to the served model's width). `flag`: "--vision P". run() calls it before the
// load, so a config that names none is refused there.
uint32_t image_token_id(const std::string& flag, const std::string& snapshot_dir, const std::string& vision_dir) {
  for (const std::string& dir : {snapshot_dir, vision_dir})
    if (const common::json::Value cfg = loader::read_json(dir + "config.json"); cfg.is_object())
      if (const common::json::Value* id = cfg.find("image_token_id"); id != nullptr && id->is_number())
        return uint32_t(id->num());
  throw std::runtime_error(flag + ": neither " + snapshot_dir + "config.json nor " + vision_dir + "config.json gives " +
                           "image_token_id, the token an image's rows replace in the prompt; add the served model's " +
                           "to its config.json");
}

// The served model's M-RoPE, before the load: the _MR kernels bake the sections an image's h and w positions take
// (kernels::vision::kMropeSection), so the mrope_section and mrope_interleaved the served model's config.json names
// (text_config's, or the top level's in a text-only export) must be theirs. The rope is the language model's: the
// tower's checkpoint (--vision P) does not decide it.
void check_mrope(const std::string& flag, const std::string& snapshot_dir) {
  const std::string path = snapshot_dir + "config.json";
  const common::json::Value cfg = loader::read_json(path);
  const common::json::Value* text = cfg.find("text_config");
  const common::json::Value& tc = text != nullptr && text->is_object() ? *text : cfg;
  const auto& want = kernels::vision::kMropeSection;
  for (const char* key : {"rope_parameters", "rope_scaling"}) {
    const common::json::Value* rp = tc.find(key);
    if (rp == nullptr || !rp->is_object()) continue;
    const std::string field = std::string(text != nullptr ? "text_config." : "") + key + ".";
    if (const common::json::Value* s = rp->find("mrope_section");
        s != nullptr && !(s->is_array() && s->arr().size() == 3 &&
                          std::ranges::equal(s->arr(), want, [](const common::json::Value& v, unsigned w) {
                            return v.is_number() && v.num() == w;
                          })))
      throw std::runtime_error(std::format("{}: {}: {}mrope_section is not [{}, {}, {}], the M-RoPE sections the "
                                           "kernels are built for; the served model's images would take other "
                                           "positions", flag, path, field, want[0], want[1], want[2]));
    if (const common::json::Value* i = rp->find("mrope_interleaved"); i != nullptr && !(i->is_bool() && i->boolean()))
      throw std::runtime_error(flag + ": " + path + ": " + field + "mrope_interleaved is not true, the M-RoPE the " +
                               "kernels are built for (h and w on every third frequency)");
  }
}

// The tower on card 0 (the embedding's), in the VRAM the plan kept for it, into options.vision: every request's images
// reach the engine through it (replica: card 1's requests too - the features cross in host memory).
VisionHeld attach_vision(server::Options& options, l0::Context& card0, const std::string& snapshot_dir,
                         const QwenVision& v) {
  if (v.dir.empty()) return {options};
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t pad = image_token_id("--vision " + v.dir, snapshot_dir, v.dir);
  auto side = std::make_shared<cli::VisionSide>(card0, v.dir, pad, v.max_pixels, v.min_pixels);
  const uint32_t tokens = cli::VisionSide::max_patches(side->processor()) / (side->merge() * side->merge());
  std::print(stderr, "vision: the tower on card 0 ({:.2f} GB) in {:.0f} ms; images from {:d} to {:d} pixels "
             "({:d} tokens at most), from {}\n", double(side->device_bytes()) / 1e9,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
             side->processor().min_pixels, side->processor().max_pixels, tokens, v.dir.c_str());
  cli::warn_without_webp();
  options.vision = std::move(side);
  return {options};
}

// the DFlash round's stop calibrated from the model's drafter: Qwen4-35B-A3B's measured rates, else Qwen3.8-Flash-Next's
const server::DraftCalib::SeedTable& dflash_seed(const std::string& snapshot_dir) {
  return cli::qwen4exp::model_name(snapshot_dir) == "Qwen4-35B-A3B" ? server::kQwen4Dflash2CalibSeed
                                                                   : server::kFlashNextDflash2CalibSeed;
}

// the confidence cut beside several requests' rows (cli::SlotsEngineT::set_draft_calib), measured served: Qwen4-35B-A3B
// one request one card 248 -> 261 t/s, tp 286 -> 301; Qwen3.8-Flash-Next keeps its policy's K (tp, one
// request 135 -> 131, the median request 189 -> 179). B70_CONFIDENCE_CUT=on|off overrides the model's choice: an
// experiment switch, kept for a Flash-Next retry once its routed experts all sit on the cards. slots_cut(true): the
// calibrated stop of a request that steps on its own adapter (a lone request; every Flash-Next request), on unless the
// switch says off - Flash-Next tp with DFlash, total decode t/s on against off: one request 201.4 / 191.5, two 155.4 /
// 147.8
bool slots_cut(bool model_cut) {
  if (const char* v = std::getenv("B70_CONFIDENCE_CUT")) {
    const std::string cut = v;
    if (cut != "on" && cut != "off") throw std::runtime_error("B70_CONFIDENCE_CUT=" + cut + ": on or off");
    return cut == "on";
  }
  return model_cut;
}
bool slots_cut(const std::string& snapshot_dir) { return slots_cut(cli::qwen4exp::model_name(snapshot_dir) == "Qwen4-35B-A3B"); }

// Qwen3.8-27B's DFlash 2 drafter: the round's stop (a lone request verifies the count of its drafts with the most
// expected ids per cost, set_draft_stop) and the confidence cut beside several requests' rows (set_draft_calib), over
// its own measured rates (qwen38_dflash2_calib_seed.h). Off unless B70_CONFIDENCE_CUT=on: measured served (BetterBench
// code greedy, one request / two, and the tool-call set, decode t/s) one card 147.5 / 111.6 / 164.6 -> 146.2 / 103.9 /
// 159.4 (tool calls the same text), tp 190.5 / 135.2 / 199.2 -> 188.1 / 136.7 / 197.6 - its verify rows cost little
// (8 rows 1.10x one row on one card), so a shorter verify saves less than the drafts it gives up.
template <class Adapter>
void q38_stop(Adapter& adapter, bool dflash, const server::Options& options) {
  adapter.set_draft_stop(dflash && !options.mtp_adaptive.fixed && slots_cut(false), server::kQwen38Dflash2CalibSeed);
}
template <class Slots>
void q38_cut(Slots& slots, bool dflash, const server::Options& options) {
  if (dflash && !options.mtp_adaptive.fixed && slots_cut(false)) slots.set_draft_calib(server::kQwen38Dflash2CalibSeed);
}

// b70-serve --parallel replica-tp - Qwen4 as two pairs of cards behind cli::ReplicaEngine and server::Scheduler,
// every layer split over a pair (Qwen4ExpTpEngine). The requests split over the pairs, each pair's KV page pool its own. The four cards are views of one
// Level Zero context; the second pair's load takes the first's host tables (the n-gram table, the embedding, the
// experts' mirrors) and its engine runs its host experts on the first's CPU pool, so host memory and the CPU hold one
// copy of the model whatever the pair count.
int serve_q4_pairs(const cli::qwen4exp::ServeArgs& a, cli::qwen4exp::DecodeArgs da, server::Options options,
                   const cli::Hardware& hw, Qwen4ExpFiles& files, bool fixed_costs,
                   const model::DFlashTargetShape& df_target) {
  namespace cq = cli::qwen4exp;
  using E = runtime::qwen4exp::Qwen4ExpTpEngine;
  using Adapter = cli::pp::PipelineEngineAdapterT<E>;
  using Slots = cli::SlotsEngineT<E>;
  const auto& full = files.full;
  auto& tokenizer = files.tokenizer;
  auto& chat_template = *files.chat_template;
  const uint32_t pairs = uint32_t(hw.pairs.size());
  da.pipe.mode = cli::Parallel::Tp;   // each pair is planned as the two-card mode
  da.parallel_given = false;
  da.cards = 2;
  da.seqs = cli::per_pair_requests(da.seqs, pairs);
  disk_namespace_tp(options);
  l0::Context root(hw.pairs[0][0]);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<std::vector<l0::Context*>> ctx;
  size_t mem = root.memory_bytes();
  for (const cli::CardPair& p : hw.pairs) {
    std::vector<l0::Context*> pc;
    for (uint32_t i = 0; i < 2; ++i) {
      l0::Context* c = ctx.empty() && i == 0 ? &root : views.emplace_back(std::make_unique<l0::Context>(root, p[i])).get();
      mem = std::min(mem, c->memory_bytes());
      pc.push_back(c);
    }
    ctx.push_back(pc);
  }
  const std::array<size_t, model::kQ4TpCards> dev{mem, mem};
  const cq::Settled s = cq::settle(full, da, dev, a.snapshot_dir, files.ple ? &*files.ple : nullptr);
  std::vector<std::unique_ptr<cq::Q4Drafter>> drafters;
  std::vector<std::unique_ptr<E>> engines;
  for (uint32_t g = 0; g < pairs; ++g) {
    std::vector<l0::Context*>& pc = ctx[g];
    std::print(stderr, "pair {:d} (cards {:d} and {:d}):\n", g, hw.pairs[g][0], hw.pairs[g][1]);
    loader::Q4LoadedModel model = [&] {
      StdoutToStderr redirect;
      return loader::load_qwen4exp(pc, a.snapshot_dir, s.max_len, s.placement, da.lm_head,
                                   s.desc.layers == full.layers ? 0 : s.desc.layers, a.loads_head(),
                                   s.tier ? &*s.tier : nullptr, s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, da.kv8,
                                   s.ple_ssd, da.pf_int8(), da.weights_cache, g ? &engines[0]->model() : nullptr);
    }();
    model.mixer_slab_bytes = s.mixer_slab_bytes;
    model.hc_slab_bytes = s.hc_slab_bytes;
    model.desc.seqs = s.desc.seqs;
    model.desc.pool_seg = s.desc.pool_seg;   // the pool's growth into the expert cache the plan made room for
    model.desc.pool_borrow = s.desc.pool_borrow;
    model.desc.mrope = cli::mrope_builds(a.vision_dir);   // --vision: the target binds the M-RoPE builds
    cq::Q4Drafter* drafter = nullptr;
    if (a.dflash.on) {
      loader::DFlashWeights w = [&] {
        StdoutToStderr redirect;
        return loader::load_drafter(cq::Q4Drafter::card(pc, true), a.dflash.model, df_target, *model.parts[0].embed,
                                    da.df_format);
      }();
      drafters.push_back(std::make_unique<cq::Q4Drafter>(pc, model, true, std::move(w), s.max_len, a.dflash.max_k));
      drafter = drafters.back().get();
    }
    runtime::qwen4exp::CpuExperts* pool = g ? engines[0]->cpu_experts() : nullptr;
    engines.push_back(std::make_unique<E>(*pc[0], *pc[1], std::move(model), s.max_len, runtime::qwen4exp::Q4TpOptions{},
                                          da.host_experts, drafter ? &drafter->d : nullptr, pool));
    if (drafter) drafter->attach(*engines[g], pc, s.max_len);
    engines[g]->set_prefill_asked(da.pp_chunk);
    engines[g]->prepare_prefill();
  }
  // the tower on pair 0's first card (settle kept its bytes off device 0 of each pair: the pairs load alike)
  const VisionHeld vision_held = attach_vision(options, root, a.snapshot_dir,
                                               QwenVision{a.vision_dir, a.vision_max_pixels, a.vision_min_pixels, 0});
  E& e0 = *engines[0];
  const uint32_t per = e0.seqs();
  if (tokenizer.vocab_used() != e0.model().desc.vocab_used)
    std::print(stderr, "note: {} defines {:d} ids, the greedy argmax masks from {:d}; sampling masks from {:d}\n",
               (a.snapshot_dir + "tokenizer.json").c_str(), tokenizer.vocab_used(), e0.model().desc.vocab_used,
               tokenizer.vocab_used());
  const std::unique_ptr<PinnedAlloc> prefix_alloc =
      make_prefix_alloc(root, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/true);
  // the batched draft and its row lists beside the drafter (the pair rule of --parallel tp)
  const bool want_rows = per > 1 && a.dflash.on && runtime::qwen4exp::rows_drafter(e0.model().desc);
  if (want_rows)
    for (auto& e : engines) e->build_rows();
  const bool rows = per > 1 && (!a.dflash.on || (want_rows && e0.rows_built()));
  const uint32_t draft_k = a.dflash.on ? std::min(a.dflash.max_k, e0.max_draft()) : a.mtp_k;
  const uint32_t chunk = runtime::qwen4exp::kTpPfChunks * e0.model().pf_rows;
  std::vector<std::unique_ptr<Slots>> slots;
  std::vector<std::unique_ptr<Adapter>> adapters;
  std::vector<cli::ReplicaEngine::Card> cards;
  std::vector<cli::ReplicaEngine::SharedPool> pools;
  for (uint32_t g = 0; g < pairs; ++g) {
    E& e = *engines[g];
    if (rows) {
      slots.push_back(std::make_unique<Slots>(e, tokenizer.vocab_used(), draft_k, /*lookup=*/false,
                                              options.prefix_cache_bytes != 0, E::kMaxRows, a.dflash.on));
      if (a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(a.snapshot_dir)) slots.back()->set_draft_calib(dflash_seed(a.snapshot_dir));
      cards.push_back({nullptr, chunk, slots.back().get()});
      continue;
    }
    if (per > 1) pools.push_back(q4_shared_pool(e, g * per));
    for (uint32_t r = 0; r < per; ++r) {
      if (per > 1) e.select(r);   // the adapter's host rows are its request's
      adapters.push_back(
          std::make_unique<Adapter>(e, tokenizer.vocab_used(), e.vocab(), draft_k, false, a.dflash.on, a.dflash.on));
      adapters.back()->set_draft_stop(a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(true),
                                      dflash_seed(a.snapshot_dir));
      cards.push_back({adapters.back().get(), chunk, nullptr, 0,
                       per > 1 ? std::function<void()>([ep = &e, r] { ep->bind(r); }) : std::function<void()>(), g});
    }
    if (per > 1) e.select(0);
  }
  Adapter& first = rows ? slots[0]->adapter(0) : *adapters[0];
  std::optional<server::LiveCost> live;   // the round costs: the table, not timed
  if (a.mtp_k > 0 || a.dflash.on) {
    const server::RowCost prior{.dflash = a.dflash.on, .v16 = 3.8};
    q4_round_costs(fixed_costs, live, first, options, server::MtpCost::qwen4_35b_tp(), prior);
    for (auto& ad : adapters) ad->set_live_costs(&*live);
    for (auto& sl : slots) sl->set_live_costs(&*live);
  }
  q4_mtp_lookup(options, first.mtp_lookup(), a.mtp_k);
  q4_dflash_lookup(options, a.dflash.on);
  cq::chat_options(options, files.eos, files.model_type);
  cli::ReplicaEngine requests(cards, options.prefix_cache_bytes != 0, /*wide_stride=*/true, std::move(pools),
                              pairs);
  cli::InPlace in = g_in_place;
  const bool dflash = a.dflash.on;
  in.set_proposer = [&adapters, &slots, dflash](uint32_t k, bool on) {
    for (auto& ad : adapters) ad->set_spec(on ? k : 0, false, on && dflash, on && dflash);
    for (auto& sl : slots) sl->set_spec(on ? k : 0);
  };
  if (e0.cpu_experts()) {   // one CPU pool serves every pair: its mode is the one switch
    runtime::qwen4exp::CpuExperts* cpu = e0.cpu_experts();
    in.set_host_experts = [cpu](const std::string& v) { cpu->set_mode(cq::host_experts_mode(v)); };
  } else {
    in.host_experts_why = da.host_experts == runtime::qwen4exp::CpuExperts::Mode::Off
                              ? "needs a restart: the server started with --host-experts gpu, which builds no CPU "
                                "route; start it with auto or cpu to switch"
                              : "every expert of this model sits on the cards: nothing is read from host memory";
  }
  options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
  for (uint32_t g = 0; g < pairs; ++g)
    std::print(stderr, "experts: pair {:d}'s host-memory experts read once in {:.0f} ms\n", g,
               engines[g]->read_host_experts());
  options.parallel_desc = "replica-tp - " + std::to_string(pairs) + " pairs of cards, each tp, " + std::to_string(per) +
                          " request" + (per > 1 ? "s" : "") + " a pair" +
                          (rows ? (e0.rows_built()
                                       ? " (a step of a pair's requests one batched draft and one verify over their rows)"
                                       : " (their prompt pieces one pass, decode a slot at a time)")
                                : std::string());
  server::Server server({tokenizer, chat_template, first}, options, &requests);
  std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
             options.host.c_str(), options.port, s.max_len);
  print_eos(files.eos);
  std::print(stderr, ", {} ({} chat format), --parallel {}: {:d} request(s) a pair on {} of {:d} positions, "
             "prefill backend {} (chunk {:d}), {}, lm_head {}, kv cache {}\n", cq::model_name(a.snapshot_dir),
             options.chat_format.name(), "replica-tp", per, q4_pool_text(e0), runtime::kKvPage,
             da.pf_int8() ? "l0-int8" : "l0", e0.model().pf_rows,
             a.dflash.on ? "dflash " + std::to_string(draft_k) + " (a drafter a pair)" : "mtp " + std::to_string(a.mtp_k),
             loader::lm_head_form_name(da.lm_head), da.kv8 ? "int8" : "bf16");
  return listen_until_stopped(server, options);
}

int serve_qwen4exp(const cli::qwen4exp::ServeArgs& a, server::Options options,
                   std::optional<cli::Hardware> hardware, std::optional<Qwen4ExpFiles>& files,
                   bool explain_auto_without_drafter) {
  namespace cq = cli::qwen4exp;
  cq::check_serve(a);
  const std::string tok_path = a.snapshot_dir + "tokenizer.json";
  cq::DecodeArgs da = a.args;
  if (!files) files.emplace(a.snapshot_dir, da);
  // Qwen4-35B-A3B with the MTP head: its mode's table (MtpCost::qwen4_35b_one_card / _tp) in place of
  // options.mtp_adaptive.cost
  const bool fixed_costs = cq::model_name(a.snapshot_dir) == "Qwen4-35B-A3B" && a.mtp_k > 0 && !a.dflash.on;
  const auto& full = files->full;
  const auto& eos = files->eos;
  auto& tokenizer = files->tokenizer;
  auto& chat_template = *files->chat_template;
  // --spec dflash: the drafter's descriptor and load form, held to its kernels and to Flash-Next before the plan
  const model::DFlashTargetShape df_target{full.name, full.layers, full.hidden, full.vocab};
  if (a.dflash.on) {
    loader::DraftFormat f{};
    const loader::DFlashCheckpoint ck = loader::flash_next::open(a.dflash.model, f);
    loader::flash_next::check(ck, df_target);
    da.dflash = ck.desc();
    da.df_format = f;
  }
  if (!hardware) hardware = cli::hardware_gate();
  da.cards = hardware->cards;
  const bool replica = da.pipe.replica();   // the model on each card, half the requests a card
  if (replica) {
    cli::require_two_devices_for_replica(da.cards);
    da.seqs = (da.seqs + 1) / 2;   // each card's engine plans its half of the requests
  }
  if (da.pipe.mode == cli::Parallel::Auto && da.seqs > 1 && da.cards == 4) {
    da.pipe.mode = cli::Parallel::ReplicaTp;
    std::print(stderr, "parallel: auto -> replica-tp (--max-num-seqs {:d} on four cards: two tp pairs, half the "
               "requests on each)\n", da.seqs);
  }
  if (da.pipe.mode == cli::Parallel::Auto && da.seqs > 1 && da.cards == 1) {
    da.pipe.mode = cli::Parallel::One;
    std::print(stderr, "parallel: auto -> 1 (--max-num-seqs {:d} on the one card visible)\n", da.seqs);
  } else if (da.pipe.mode == cli::Parallel::Auto && da.seqs > 1) {
    da.pipe.mode = cli::Parallel::Tp;
    std::print(stderr, "parallel: auto -> tp (--max-num-seqs {:d}: every layer split over both cards, the requests on "
               "one KV page pool)\n", da.seqs);
  } else if (da.pipe.mode == cli::Parallel::Auto && da.cards >= 2 &&
             ((da.layers == 0 && !da.layers_auto) || cq::is_flash_next(a.snapshot_dir))) {
    da.pipe.mode = cli::Parallel::Tp;
    std::print(stderr, "parallel: auto -> tp (one request at a time: every layer split over both cards, the fastest "
               "session)\n");
  }
  if (explain_auto_without_drafter)
    std::print(stderr, "spec: auto -> mtp ({})\n", cq::auto_keeps_head("", da.pipe.mode, da.seqs, cli::dflash::kDflashSlots));
  // the round costs of the mode just settled (fixed_round_costs: a table, not timed; Qwen4-35B-A3B's MTP head passes
  // its own)
  const bool split = da.pipe.tp() || da.pipe.pairs();
  if (a.dflash.on)
    options.mtp_adaptive.cost =
        cq::model_name(a.snapshot_dir) == "Qwen4-35B-A3B"
            ? (split ? server::MtpCost::qwen4_35b_dflash_tp() : server::MtpCost::qwen4_35b_dflash_one_card())
            : (split ? server::MtpCost::tp_flash_next_dflash() : server::MtpCost::flash_next_dflash());
  else
    options.mtp_adaptive.cost = split ? server::MtpCost::tp_flash_next() : server::MtpCost::flash_next();
  if (da.pipe.pairs()) {
    cli::require_four_devices_for_pairs(da.cards);
    return serve_q4_pairs(a, da, std::move(options), *hardware, *files, fixed_costs, df_target);
  }
  const uint32_t devs = cq::devices_of(da);
  if (devs == 2) cli::require_two_devices_for_tp(da.cards);
  std::unique_ptr<l0::Context> c0 = std::make_unique<l0::Context>(cli::active_pair[0]);
  std::unique_ptr<l0::Context> c1 = devs == 2 || replica ? std::make_unique<l0::Context>(*c0, cli::active_pair[1]) : nullptr;
  std::vector<l0::Context*> ctx = {c0.get()};
  if (c1 && !replica) ctx.push_back(c1.get());
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), c1 ? c1->memory_bytes() : c0->memory_bytes()};
  const cq::Settled s = cq::settle(full, da, dev, a.snapshot_dir, files->ple ? &*files->ple : nullptr);
  loader::Q4LoadedModel model = [&] {
    StdoutToStderr redirect;
    return loader::load_qwen4exp(ctx, a.snapshot_dir, s.max_len, s.placement, da.lm_head,
                                 s.desc.layers == full.layers ? 0 : s.desc.layers, a.loads_head(),
                                 s.tier ? &*s.tier : nullptr, s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, da.kv8,
                                 s.ple_ssd, da.pf_int8(), da.weights_cache);
  }();
  model.mixer_slab_bytes = s.mixer_slab_bytes;
  model.hc_slab_bytes = s.hc_slab_bytes;
  model.desc.seqs = s.desc.seqs;   // --max-num-seqs: the requests' state the plan counted
  model.desc.pool_seg = s.desc.pool_seg;   // the pool's growth into the expert cache the plan made room for
  model.desc.pool_borrow = s.desc.pool_borrow;
  model.desc.mrope = cli::mrope_builds(a.vision_dir);   // --vision: the target binds the M-RoPE builds
  // the DFlash 2 drafter (cli/qwen4exp_dflash.h): its weights on the last card (tp: card 0)
  std::optional<cq::Q4Drafter> drafter;
  if (a.dflash.on) {
    loader::DFlashWeights w = [&] {
      StdoutToStderr redirect;
      return loader::load_drafter(cq::Q4Drafter::card(ctx, da.pipe.tp()), a.dflash.model, df_target,
                                  *model.parts[0].embed, da.df_format);
    }();
    drafter.emplace(ctx, model, da.pipe.tp(), std::move(w), s.max_len, a.dflash.max_k);
  }
  // --vision: the tower on card 0 (attach_vision)
  const QwenVision vision{a.vision_dir, a.vision_max_pixels, a.vision_min_pixels, 0};
  if (da.pipe.tp()) {   // tensor parallel - every layer's half on each card (Qwen4ExpTpEngine)
    disk_namespace_tp(options);
    runtime::qwen4exp::Qwen4ExpTpEngine engine(*c0, *c1, std::move(model), s.max_len, {}, da.host_experts,
                                               drafter ? &drafter->d : nullptr);
    if (drafter) drafter->attach(engine, ctx, s.max_len);
    engine.set_prefill_asked(da.pp_chunk);
    engine.prepare_prefill();   // both cards' prefill scratch and the binaries' check at load, not in a request
    const VisionHeld vision_held = attach_vision(options, engine.context(0), a.snapshot_dir, vision);
    using Q4TpAdapter = cli::pp::PipelineEngineAdapterT<runtime::qwen4exp::Qwen4ExpTpEngine>;
    if (engine.seqs() > 1 && drafter && cq::Q4Drafter::rows_drafter(engine)) engine.build_rows();
    if (engine.seqs() > 1 && (!a.dflash.on || engine.rows_built())) {
      // the scheduler over cli::SlotsEngineT: multi-slot pass prefill with mid-pass grid snapshots; when row verify
      // lists are built, a step of several requests is one batched draft and one verify over all their rows, else each
      // slot steps through its own adapter
      cq::chat_options(options, eos, files->model_type);
      const std::unique_ptr<PinnedAlloc> prefix_alloc =
          make_prefix_alloc(*c0, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/true);
      using Q4TpSlots = cli::SlotsEngineT<runtime::qwen4exp::Qwen4ExpTpEngine>;
      const uint32_t draft_k = a.dflash.on ? std::min(a.dflash.max_k, engine.max_draft()) : a.mtp_k;
      Q4TpSlots slots(engine, tokenizer.vocab_used(), draft_k, /*lookup=*/false, options.prefix_cache_bytes != 0,
                      runtime::qwen4exp::Qwen4ExpTpEngine::kMaxRows, a.dflash.on);
      if (a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(a.snapshot_dir))
        slots.set_draft_calib(dflash_seed(a.snapshot_dir));
      q4_mtp_lookup(options, slots.adapter(0).mtp_lookup(), a.mtp_k);
      q4_dflash_lookup(options, a.dflash.on);
      std::optional<server::LiveCost> live;   // the round costs: the table, not timed
      if (a.mtp_k > 0 || a.dflash.on) {
        q4_round_costs(fixed_costs, live, slots.adapter(0), options, server::MtpCost::qwen4_35b_tp(),
                       server::RowCost{.dflash = a.dflash.on, .v16 = 3.8});
        slots.set_live_costs(&*live);
      }
      cli::InPlace in = g_in_place;
      host_experts_switch(in, engine.cpu_experts(), da.host_experts);
      in.set_proposer = [&slots](uint32_t k, bool on) { slots.set_spec(on ? k : 0); };
      options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
      std::print(stderr, "experts: the host-memory experts read once on both cards in {:.0f} ms\n",
                 engine.read_host_experts());
      options.parallel_desc = "tp - every layer split over 2 cards, " + std::to_string(engine.seqs()) +
                              " requests on one KV page pool a card (" +
                              (engine.rows_built() ? "a step of several requests is one batched draft and one verify "
                                                     "over all their rows"
                                                   : "their prompt pieces one pass, decode a slot at a time") +
                              ")";
      server::Server server({tokenizer, chat_template, slots.adapter(0)}, options, &slots);
      std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
                 options.host.c_str(), options.port, s.max_len);
      print_eos(eos);
      std::print(stderr, ", {} ({} chat format), --parallel tp: {:d} requests in flight on {} of {:d} "
                 "positions a card, prefill backend {} (chunk {:d}, one pass for every request's piece), {}, "
                 "lm_head {}, kv cache {}\n",
                 cq::model_name(a.snapshot_dir), options.chat_format.name(), engine.seqs(), q4_pool_text(engine),
                 runtime::kKvPage, da.pf_int8() ? "l0-int8" : "l0", engine.model().pf_rows,
                 a.dflash.on ? "dflash " + std::to_string(draft_k) + " (a drafter session a request; a step of two K <= " +
                                   std::to_string(engine.rows_max_k(2)) + ", of more K <= " +
                                   std::to_string(engine.rows_max_k(3)) + ")"
                             : "mtp " + std::to_string(a.mtp_k),
                 loader::lm_head_form_name(da.lm_head), da.kv8 ? "int8" : "bf16");
      return listen_until_stopped(server, options);
    }
    if (engine.seqs() > 1) {   // several requests on both cards' KV page pools: an adapter a request, its own thread
      std::vector<std::unique_ptr<Q4TpAdapter>> adapters;
      for (uint32_t r = 0; r < engine.seqs(); ++r) {
        engine.select(r);   // the adapter's host rows are its request's
        adapters.push_back(std::make_unique<Q4TpAdapter>(
            engine, tokenizer.vocab_used(), engine.vocab(),
            a.dflash.on ? std::min(a.dflash.max_k, engine.max_draft()) : a.mtp_k, false, a.dflash.on, a.dflash.on));
        adapters.back()->set_draft_stop(a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(true),
                                        dflash_seed(a.snapshot_dir));
      }
      engine.select(0);
      std::optional<server::LiveCost> live;   // the round costs: the table, not timed
      if (a.mtp_k > 0 || a.dflash.on) {
        q4_round_costs(fixed_costs, live, *adapters[0], options, server::MtpCost::qwen4_35b_tp(),
                       server::RowCost{.dflash = a.dflash.on, .v16 = 3.8});
        for (auto& ad : adapters) ad->set_live_costs(&*live);
      }
      q4_mtp_lookup(options, adapters[0]->mtp_lookup(), a.mtp_k);
      q4_dflash_lookup(options, a.dflash.on);
      cq::chat_options(options, eos, files->model_type);
      const std::unique_ptr<PinnedAlloc> prefix_alloc =
          make_prefix_alloc(*c0, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/true);
      // the requests take turns on the cards a step at a time (Qwen4ExpTpEngine: one request's lists at a time); a
      // prompt is cut a group of chunks at a time (the cards' kTpPfChunks in flight kept), so another request's step
      // waits at most a group
      std::vector<cli::ReplicaEngine::Card> cards;
      for (uint32_t r = 0; r < engine.seqs(); ++r)
        cards.push_back({adapters[r].get(), runtime::qwen4exp::kTpPfChunks * engine.model().pf_rows, nullptr, 0,
                         [&engine, r] { engine.bind(r); }});
      cli::ReplicaEngine requests(cards, options.prefix_cache_bytes != 0, /*wide_stride=*/true,
                                    q4_shared_pool(engine));
      std::print(stderr, "experts: the host-memory experts read once on both cards in {:.0f} ms\n",
                 engine.read_host_experts());
      options.parallel_desc = "tp - every layer split over 2 cards, " + std::to_string(engine.seqs()) +
                              " requests on one KV page pool a card, a step at a time";
      server::Server server({tokenizer, chat_template, *adapters[0]}, options, &requests);
      std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
                 options.host.c_str(), options.port, s.max_len);
      print_eos(eos);
      std::print(stderr, ", {} ({} chat format), --parallel tp: {:d} requests on {} of {:d} "
                 "positions a card, prefill backend {} (chunk {:d}, a group at a time), {}, lm_head {}, kv cache "
                 "{}\n", cq::model_name(a.snapshot_dir), options.chat_format.name(), engine.seqs(), q4_pool_text(engine), runtime::kKvPage,
                 da.pf_int8() ? "l0-int8" : "l0", engine.model().pf_rows,
                 a.dflash.on ? "dflash " + std::to_string(engine.max_draft()) + " (a drafter session a request)"
                             : "mtp " + std::to_string(a.mtp_k),
                 loader::lm_head_form_name(da.lm_head), da.kv8 ? "int8" : "bf16");
      return listen_until_stopped(server, options);
    }
    Q4TpAdapter engine_adapter(
        engine, tokenizer.vocab_used(), engine.vocab(),
        a.dflash.on ? std::min(a.dflash.max_k, engine.max_draft()) : a.mtp_k, false, a.dflash.on, a.dflash.on);
    // DFlash: the drafter drafts its deepest block and a round verifies the count with the most expected ids per cost
    // (--spec-fixed-k: all of them)
    engine_adapter.set_draft_stop(a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(true),
                                  dflash_seed(a.snapshot_dir));
    std::optional<server::LiveCost> live;   // the round costs: the table, not timed
    // the 16-row list's prior until a lookup verify times it: its measured cost, 3.8 plain steps (the list 3.84 / 3.67
    // at 4k / 32k)
    if (a.mtp_k > 0 || a.dflash.on)
      q4_round_costs(fixed_costs, live, engine_adapter, options, server::MtpCost::qwen4_35b_tp(),
                     server::RowCost{.dflash = a.dflash.on, .v16 = 3.8});
    q4_mtp_lookup(options, engine_adapter.mtp_lookup(), a.mtp_k);
    q4_dflash_lookup(options, a.dflash.on);
    cq::chat_options(options, eos, files->model_type);
    const std::unique_ptr<PinnedAlloc> prefix_alloc =
        make_prefix_alloc(*c0, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/true);
    cli::InPlace in = g_in_place;
    host_experts_switch(in, engine.cpu_experts(), da.host_experts);
    reconfigure_in_place(options, engine_adapter, a.dflash.on, a.dflash.on, in);
    // After every pinned allocation (the prefix cache's too): the first request does not pay the mirrors' first reads.
    std::print(stderr, "experts: the host-memory experts read once on both cards in {:.0f} ms\n",
               engine.read_host_experts());
    options.parallel_desc = "tp - every layer split over 2 cards";
    server::Server server({tokenizer, chat_template, engine_adapter}, options);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
               options.host.c_str(), options.port, s.max_len);
    print_eos(eos);
    std::print(stderr,
               ", {} {} ({} chat format), --parallel tp ({:d} launches a token a card), prefill "
               "backend {} (chunk {:d}), attention flash, {}{}, lm_head {}, kv cache {}, prefix snapshots: state "
               "{:d} B, blocks {:d} B a position\n",
               cq::model_name(a.snapshot_dir), engine.model().desc.layers < engine.model().checkpoint_layers
                   ? "--layers " + std::to_string(engine.model().desc.layers)
                   : std::string("whole"),
               options.chat_format.name(), engine.launches(0), da.pf_int8() ? "l0-int8" : "l0", engine.model().pf_rows,
               a.dflash.on ? "dflash " + std::to_string(engine.max_draft())
                           : "mtp " + std::to_string(engine.mtp() ? a.mtp_k : 0),
               engine.mtp()  ? " (the head whole on card 1)"
               : a.dflash.on ? std::string(" (the DFlash 2 drafter, ") + loader::draft_format_name(da.df_format) +
                                   ", its layers on card 0, its head on card 1)"
                             : std::string(""),
               loader::lm_head_form_name(da.lm_head),
               da.kv8 ? "int8" : "bf16", engine.state_bytes(), engine.kv_bytes(4) / 4);
    return listen_until_stopped(server, options);
  }
  if (model.desc.layers < model.checkpoint_layers)
    std::print(stderr, "layers: {:d} of the checkpoint's {:d} (--layers: development mode)\n", model.desc.layers,
               model.checkpoint_layers);
  runtime::PipelineOptions opt;
  runtime::qwen4exp::Qwen4ExpEngine engine(*ctx.front(), std::move(model), s.max_len, /*debug_tap=*/false, opt, {},
                                           da.host_experts, drafter ? &drafter->d : nullptr);
  if (drafter) drafter->attach(engine, ctx, s.max_len);
  engine.set_prefill_asked(da.pp_chunk);
  engine.prepare_prefill();   // every card's prefill scratch and the binaries' check at load, not in a request
  std::print(stderr, "{}\n", engine.memory_line().c_str());
  const VisionHeld vision_held = attach_vision(options, engine.context(), a.snapshot_dir, vision);
  if (tokenizer.vocab_used() != engine.model().desc.vocab_used)
    std::print(stderr, "note: {} defines {:d} ids, the greedy argmax masks from {:d}; sampling masks from {:d}\n",
               tok_path.c_str(), tokenizer.vocab_used(), engine.model().desc.vocab_used, tokenizer.vocab_used());
  using Q4Adapter = cli::pp::PipelineEngineAdapterT<runtime::qwen4exp::Qwen4ExpEngine>;
  if (replica) {   // the same plan loaded again on card 1, its own engine; each card's requests behind the scheduler
    const std::vector<l0::Context*> ctx1 = {c1.get()};
    loader::Q4LoadedModel model1 = [&] {
      StdoutToStderr redirect;
      return loader::load_qwen4exp(ctx1, a.snapshot_dir, s.max_len, s.placement, da.lm_head,
                                   s.desc.layers == full.layers ? 0 : s.desc.layers, a.loads_head(),
                                   s.tier ? &*s.tier : nullptr, s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, da.kv8,
                                   s.ple_ssd, da.pf_int8(), da.weights_cache);
    }();
    model1.mixer_slab_bytes = s.mixer_slab_bytes;
    model1.hc_slab_bytes = s.hc_slab_bytes;
    model1.desc.seqs = s.desc.seqs;
    model1.desc.pool_seg = s.desc.pool_seg;   // the pool's growth into the expert cache the plan made room for
    model1.desc.pool_borrow = s.desc.pool_borrow;
    model1.desc.mrope = cli::mrope_builds(a.vision_dir);
    std::optional<cq::Q4Drafter> drafter1;   // card 1's own drafter (weights, ring, sessions), as card 0's
    if (a.dflash.on) {
      loader::DFlashWeights w = [&] {
        StdoutToStderr redirect;
        return loader::load_drafter(*c1, a.dflash.model, df_target, *model1.parts[0].embed, da.df_format);
      }();
      drafter1.emplace(ctx1, model1, false, std::move(w), s.max_len, a.dflash.max_k);
    }
    runtime::qwen4exp::Qwen4ExpEngine engine1(*ctx1.front(), std::move(model1), s.max_len, /*debug_tap=*/false, opt, {},
                                              da.host_experts, drafter1 ? &drafter1->d : nullptr);
    if (drafter1) drafter1->attach(engine1, ctx1, s.max_len);
    engine1.set_prefill_asked(da.pp_chunk);
    engine1.prepare_prefill();
    std::print(stderr, "card 1: {}\n", engine1.memory_line().c_str());
    const std::array<runtime::qwen4exp::Qwen4ExpEngine*, 2> engines = {&engine, &engine1};
    const uint32_t per = engine.seqs();   // each card's requests: one, or several on its KV page pool
    const std::unique_ptr<PinnedAlloc> prefix_alloc =
        make_prefix_alloc(*c0, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/true);
    // several requests a card with the rows lists (MTP or the drafter): each card its one-card scheduler
    // (cli::SlotsEngineT) - a step of the card's requests one draft and one verify over all their rows, their prompt
    // pieces one pass - else a request a thread (the requests taking turns on their card)
    if (per > 1)
      for (runtime::qwen4exp::Qwen4ExpEngine* e : engines) e->build_rows();
    const bool rows = per > 1 && (!a.dflash.on || (engine.rows_built() && engine1.rows_built()));
    using Q4Slots = cli::SlotsEngineT<runtime::qwen4exp::Qwen4ExpEngine>;
    std::vector<std::unique_ptr<Q4Slots>> slots;
    std::vector<std::unique_ptr<Q4Adapter>> adapters;
    std::vector<cli::ReplicaEngine::Card> cards;
    std::vector<cli::ReplicaEngine::SharedPool> pools;
    for (uint32_t g = 0; g < 2; ++g) {
      runtime::qwen4exp::Qwen4ExpEngine& e = *engines[g];
      if (rows) {
        slots.push_back(std::make_unique<Q4Slots>(e, tokenizer.vocab_used(), a.dflash.on ? a.dflash.max_k : a.mtp_k,
                                                  /*lookup=*/false, options.prefix_cache_bytes != 0, runtime::qwen4exp::Qwen4ExpEngine::kMaxRows,
                                                  a.dflash.on));
        if (a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(a.snapshot_dir)) slots.back()->set_draft_calib(dflash_seed(a.snapshot_dir));
        cards.push_back({nullptr, e.model().pf_rows, slots.back().get()});
        continue;
      }
      if (per > 1) pools.push_back(q4_shared_pool(e, g * per));
      for (uint32_t r = 0; r < per; ++r) {
        if (per > 1) e.select(r);   // the adapter's host rows are its request's
        adapters.push_back(std::make_unique<Q4Adapter>(e, tokenizer.vocab_used(), e.vocab(),
                                                       a.dflash.on ? a.dflash.max_k : a.mtp_k, false, a.dflash.on,
                                                       a.dflash.on));
        adapters.back()->set_draft_stop(a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(true),
                                        dflash_seed(a.snapshot_dir));
        cards.push_back({adapters.back().get(), e.model().pf_rows, nullptr, 0,
                         per > 1 ? std::function<void()>([ep = &e, r] { ep->bind(r); }) : std::function<void()>(), g});
      }
      if (per > 1) e.select(0);
    }
    auto& first = rows ? slots[0]->adapter(0) : *adapters[0];
    std::optional<server::LiveCost> live;   // the round costs: the table, not timed
    if (a.mtp_k > 0 || a.dflash.on) {
      q4_round_costs(fixed_costs, live, first, options, server::MtpCost::qwen4_35b_one_card(),
                     fixed_costs ? server::RowCost::qwen4_35b_one_card()
                                 : server::RowCost{.dflash = a.dflash.on, .v16 = 4.2});
      for (auto& ad : adapters) ad->set_live_costs(&*live);
      for (auto& sl : slots) sl->set_live_costs(&*live);
    }
    q4_mtp_lookup(options, first.mtp_lookup(), a.mtp_k);
    q4_dflash_lookup(options, a.dflash.on);
    cq::chat_options(options, eos, files->model_type);
    cli::ReplicaEngine requests(cards, options.prefix_cache_bytes != 0, /*wide_stride=*/true, std::move(pools));
    cli::InPlace in = g_in_place;
    in.set_proposer = [&adapters, &slots, dflash = a.dflash.on](uint32_t k, bool on) {
      for (auto& ad : adapters) ad->set_spec(on ? k : 0, false, on && dflash, on && dflash);
      for (auto& sl : slots) sl->set_spec(on ? k : 0);
    };
    options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
    std::print(stderr, "experts: the host-memory experts read once on card 0 in {:.0f} ms, card 1 in {:.0f} ms\n",
               engine.read_host_experts(), engine1.read_host_experts());
    options.parallel_desc = "replica - the model on each of 2 cards, " + std::to_string(per) + " request" +
                            (per > 1 ? "s on its KV page pool" : "") + " a card" +
                            (rows ? (engine.rows_built()
                                         ? std::string(" (a step of a card's requests ") +
                                               (a.dflash.on ? "one batched draft and " : "") +
                                               "one verify over their rows, their prompt pieces one pass)"
                                         : std::string(" (their prompt pieces one pass, decode a slot at a time)"))
                                  : std::string());
    server::Server server({tokenizer, chat_template, first}, options, &requests);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
               options.host.c_str(), options.port, s.max_len);
    print_eos(eos);
    std::print(stderr, ", {} ({} chat format), --parallel replica: {:d} request(s) a card{}, prefill backend {} (chunk "
               "{:d}), {}, lm_head {}, kv cache {}\n", cq::model_name(a.snapshot_dir), options.chat_format.name(),
               per, per > 1 ? " on " + q4_pool_text(engine) + " of " +
                                  std::to_string(runtime::kKvPage) + " positions" : std::string(),
               da.pf_int8() ? "l0-int8" : "l0", engine.model().pf_rows,
               a.dflash.on ? "dflash " + std::to_string(a.dflash.max_k) + " (a drafter a card" +
                                 (per > 1 ? ", a session a request)" : ")")
                           : "mtp " + std::to_string(a.mtp_k),
               loader::lm_head_form_name(da.lm_head),
               da.kv8 ? "int8" : "bf16");
    return listen_until_stopped(server, options);
  }
  if (engine.seqs() > 1) engine.build_rows();
  if (engine.seqs() > 1 && (!a.dflash.on || engine.rows_built())) {
    // one card: the scheduler over cli::SlotsEngineT - several requests' prompt pieces in one pass with mid-pass
    // grid snapshots; when row verify lists are built, a step of several is one verify over all their rows, else each
    // slot steps through its own adapter
    cq::chat_options(options, eos, files->model_type);
    const std::unique_ptr<PinnedAlloc> prefix_alloc =
        make_prefix_alloc(*c0, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/false);
    using Q4Slots = cli::SlotsEngineT<runtime::qwen4exp::Qwen4ExpEngine>;
    Q4Slots slots(engine, tokenizer.vocab_used(), a.dflash.on ? a.dflash.max_k : a.mtp_k, /*lookup=*/false,
                  options.prefix_cache_bytes != 0, runtime::qwen4exp::Qwen4ExpEngine::kMaxRows, a.dflash.on);
    if (a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(a.snapshot_dir)) slots.set_draft_calib(dflash_seed(a.snapshot_dir));
    q4_mtp_lookup(options, slots.adapter(0).mtp_lookup(), a.mtp_k);
    q4_dflash_lookup(options, a.dflash.on);
    std::optional<server::LiveCost> live;   // the round costs: the table, not timed
    if (a.mtp_k > 0 || a.dflash.on) {
      q4_round_costs(fixed_costs, live, slots.adapter(0), options, server::MtpCost::qwen4_35b_one_card(),
                     fixed_costs ? server::RowCost::qwen4_35b_one_card()
                                 : server::RowCost{.dflash = a.dflash.on, .v16 = 4.2});
      slots.set_live_costs(&*live);
    }
    cli::InPlace in = g_in_place;
    host_experts_switch(in, engine.cpu_experts(), da.host_experts);
    in.set_proposer = [&slots](uint32_t k, bool on) { slots.set_spec(on ? k : 0); };
    options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
    std::print(stderr, "experts: the host-memory experts read once in {:.0f} ms\n", engine.read_host_experts());
    options.parallel_desc = "1 - one card, " + std::to_string(engine.seqs()) + " requests on one KV page pool" +
                            (engine.rows_built() ? std::string(" (a step of several requests is ") +
                                                       (a.dflash.on ? "one batched draft and " : "") +
                                                       "one verify over all their rows, their prompt pieces one pass)"
                                                 : std::string(" (their prompt pieces one pass, decode a slot at a time)"));
    server::Server server({tokenizer, chat_template, slots.adapter(0)}, options, &slots);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
               options.host.c_str(), options.port, s.max_len);
    print_eos(eos);
    std::print(stderr, ", {} ({} chat format), {}: {:d} requests in flight on {} of {:d} "
               "positions, prefill backend {} (chunk {:d}, one pass for every request's piece), {}, lm_head {}, "
               "kv cache {}\n",
               cq::model_name(a.snapshot_dir), options.chat_format.name(), "--parallel 1", engine.seqs(),
               q4_pool_text(engine), runtime::kKvPage, da.pf_int8() ? "l0-int8" : "l0", engine.model().pf_rows,
               a.dflash.on ? "dflash " + std::to_string(a.dflash.max_k) + " (a drafter session a request; a step of " +
                                 "two K <= " + std::to_string(engine.rows_max_k(2)) + " a request, of more K <= " +
                                 std::to_string(engine.rows_max_k(3)) + ")"
                           : "mtp " + std::to_string(a.mtp_k),
               loader::lm_head_form_name(da.lm_head), da.kv8 ? "int8" : "bf16");
    return listen_until_stopped(server, options);
  }
  if (engine.seqs() > 1) {   // several requests in flight: an adapter a request, its calls on its own thread
    std::vector<std::unique_ptr<Q4Adapter>> adapters;
    for (uint32_t r = 0; r < engine.seqs(); ++r) {
      engine.select(r);   // the adapter's host rows are its request's
      adapters.push_back(std::make_unique<Q4Adapter>(engine, tokenizer.vocab_used(), engine.vocab(),
                                                     a.dflash.on ? a.dflash.max_k : a.mtp_k, false, a.dflash.on,
                                                     a.dflash.on));
      adapters.back()->set_draft_stop(a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(true),
                                      dflash_seed(a.snapshot_dir));
    }
    engine.select(0);
    std::optional<server::LiveCost> live;   // the round costs: the table, not timed
    if (a.mtp_k > 0 || a.dflash.on) {
      q4_round_costs(fixed_costs, live, *adapters[0], options, server::MtpCost::qwen4_35b_one_card(),
                     server::RowCost{.dflash = a.dflash.on, .v16 = 4.2});
      for (auto& ad : adapters) ad->set_live_costs(&*live);
    }
    q4_mtp_lookup(options, adapters[0]->mtp_lookup(), a.mtp_k);
    q4_dflash_lookup(options, a.dflash.on);
    cq::chat_options(options, eos, files->model_type);
    const std::unique_ptr<PinnedAlloc> prefix_alloc =
        make_prefix_alloc(*c0, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/c1 != nullptr);
    // a prompt is cut a chunk at a time, so the other request's step waits at most that; with the prefix cache the cuts stop at the snapshot points, wide to the
    // prompt's end (no tail rule: the call that holds the end cuts at its last block end, Qwen4ExpEngine::prefill)
    std::vector<cli::ReplicaEngine::Card> cards;
    for (uint32_t r = 0; r < engine.seqs(); ++r)
      cards.push_back({adapters[r].get(), engine.model().pf_rows, nullptr, 0, [&engine, r] { engine.bind(r); }});
    cli::ReplicaEngine requests(cards, options.prefix_cache_bytes != 0, /*wide_stride=*/true,
                                    q4_shared_pool(engine));
    cli::InPlace in = g_in_place;
    host_experts_switch(in, engine.cpu_experts(), da.host_experts);
    in.set_proposer = [&adapters, dflash = a.dflash.on](uint32_t k, bool on) {
      for (auto& ad : adapters) ad->set_spec(on ? k : 0, false, on && dflash, on && dflash);
    };
    options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
    // After every pinned allocation (the prefix cache's too): the first request does not pay the mirrors' first reads.
    std::print(stderr, "experts: the host-memory experts read once in {:.0f} ms\n", engine.read_host_experts());
    options.parallel_desc = "1 - one card, " + std::to_string(engine.seqs()) +
                            " requests on one KV page pool (the requests take turns a step at a time)";
    server::Server server({tokenizer, chat_template, *adapters[0]}, options, &requests);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
               options.host.c_str(), options.port, s.max_len);
    print_eos(eos);
    std::print(stderr, ", {} ({} chat format), {}: {:d} requests in "
               "flight on {} of {:d} positions, prefill backend {} (chunk {:d}, one at a time), "
               "{}, lm_head {}, kv cache {}\n",
               cq::model_name(a.snapshot_dir), options.chat_format.name(), "--parallel 1",
               engine.seqs(), q4_pool_text(engine), runtime::kKvPage,
               da.pf_int8() ? "l0-int8" : "l0", engine.model().pf_rows,
               a.dflash.on ? "dflash " + std::to_string(a.dflash.max_k) + " (a drafter session a request)"
                           : "mtp " + std::to_string(a.mtp_k),
               loader::lm_head_form_name(da.lm_head), da.kv8 ? "int8" : "bf16");
    return listen_until_stopped(server, options);
  }
  Q4Adapter engine_adapter(engine, tokenizer.vocab_used(), engine.vocab(), a.dflash.on ? a.dflash.max_k : a.mtp_k,
                           false, a.dflash.on, a.dflash.on);
  // DFlash: the drafter drafts its deepest block and a round verifies the count with the most expected ids per cost
  // (--spec-fixed-k: all of them)
  engine_adapter.set_draft_stop(a.dflash.on && !options.mtp_adaptive.fixed && slots_cut(true),
                                dflash_seed(a.snapshot_dir));
  std::optional<server::LiveCost> live;   // the round costs: the table, not timed
  // the 16-row list's prior until a lookup verify times it: 4.0 / 4.4 plain steps at 4k / 32k
  if (a.mtp_k > 0 || a.dflash.on)
    q4_round_costs(fixed_costs, live, engine_adapter, options, server::MtpCost::qwen4_35b_one_card(),
                   server::RowCost{.dflash = a.dflash.on, .v16 = 4.2});
  q4_mtp_lookup(options, engine_adapter.mtp_lookup(), a.mtp_k);
  q4_dflash_lookup(options, a.dflash.on);
  cq::chat_options(options, eos, files->model_type);
  // Pinned host memory of the one context both cards share: either device's copies reach it.
  const std::unique_ptr<PinnedAlloc> prefix_alloc =
      make_prefix_alloc(*c0, a.prefix_auto, a.prefix_cache_gb, options, c1 != nullptr);
  cli::InPlace in = g_in_place;
  host_experts_switch(in, engine.cpu_experts(), da.host_experts);
  reconfigure_in_place(options, engine_adapter, a.dflash.on, a.dflash.on, in);
  // After every pinned allocation (the prefix cache's too): the first request does not pay the mirrors' first reads.
  std::print(stderr, "experts: the host-memory experts read once in {:.0f} ms\n", engine.read_host_experts());
  options.parallel_desc = "1 card";
  server::Server server({tokenizer, chat_template, engine_adapter}, options);
  const std::string placement = "--parallel 1";
  std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
             options.host.c_str(), options.port, s.max_len);
  print_eos(eos);
  std::print(stderr,
             ", {} {} ({} chat format), {}, prefill backend {} (chunk {:d}), flash attention, "
             "{}{}, lm_head {}, kv cache {}, prefix snapshots: state {:d} B (GDN, PLE, indexer tails{}), "
             "blocks {:d} B a position\n",
             cq::model_name(a.snapshot_dir), engine.model().desc.layers < engine.model().checkpoint_layers
                 ? "--layers " + std::to_string(engine.model().desc.layers)
                 : std::string("whole"),
             options.chat_format.name(), placement.c_str(), da.pf_int8() ? "l0-int8" : "l0", engine.model().pf_rows,
             a.dflash.on ? "dflash " + std::to_string(a.dflash.max_k) : "mtp " + std::to_string(a.mtp_k),
             engine.mtp()  ? " (the head: reuse selection)"
             : a.dflash.on ? std::string(" (the DFlash 2 drafter, ") + loader::draft_format_name(da.df_format) + ")"
                           : std::string(""),
             loader::lm_head_form_name(da.lm_head), da.kv8 ? "int8" : "bf16", engine.state_bytes(),
             engine.mtp() ? ", the head's" : a.dflash.on ? ", the drafter's ring" : "",
             engine.kv_bytes(4) / 4);
  return listen_until_stopped(server, options);
}

// The drafter's startup line - `what`, the drafter taken from the HF cache and the release it was made from - and,
// when a newer drafter replaces that release for `model`, the line naming it (cli/drafter_origin.h).
void print_drafter(const char* what, const std::string& drafter, const std::string& model) {
  const cli::drafter_origin::Origin origin = cli::drafter_origin::read(drafter);
  std::print(stderr, "{} (the DFlash 2 drafter {} from the HF cache{})\n", what, drafter,
             cli::drafter_origin::describe(origin));
  const std::string warning = cli::drafter_origin::warning(model, origin);
  if (!warning.empty()) std::print(stderr, "{}\n", warning);
}

// The tail of a speculative policy's startup line: its AdaptiveK cost table, in plain steps.
void print_cost_table(const server::MtpCost& c) {
  std::print(stderr, "cost verify M=1..{:d}", c.verify.size());
  for (double v : c.verify) std::print(stderr, " {:.3f}", v);
  std::print(stderr, ", draft k=1..{:d}", c.draft.size());
  for (double v : c.draft) std::print(stderr, " {:.3f}", v);
  std::print(stderr, " (plain steps)\n");
}

// The speculative proposer's startup lines (auto policy).
void print_proposer(const server::Options& options, bool mtp_auto) {
  if (mtp_auto) {
    std::print(stderr, "mtp auto: ");
    print_cost_table(options.mtp_adaptive.cost);
  }
}

// b70-serve --parallel tp - Qwen3.8 with every layer split over two B70s (runtime::TpEngine) behind
// cli::pp::PipelineEngineAdapterT, whose engine interface TpEngine has (MTP, prompt lookup, the host sampler over the
// gathered logits rows and the snapshots). b70-decode --parallel tp's flow (cli/tp_decode.h):
// both cards in one Level Zero context with peer access both ways, each card's slice loaded straight onto it (with the
// MTP head whole on each card when a proposer needs it), max_len planned on both cards with the prefill scratch and
// the head, the two-card prefill prepared before the first request. The prefix cache's entries are the one-card host
// layouts (runtime/tp_gather.h), keyed like one card's, and its hook fires at the TP pair stride (tp_prefill_chunks).
// --parallel's refusals ran in run(), before the device.
using cli::TpServe;

int serve_tp(const TpServe& a, server::Options options, TokAdapter& tokenizer,
             TemplateAdapter& chat_template) {
  disk_namespace_tp(options);
  cli::require_two_devices_for_tp(l0::Context::gpu_count());
  l0::Context d0(cli::active_pair[0]);
  l0::Context d1(d0, cli::active_pair[1]);
  cli::TpPair pair(d0, d1, a, tokenizer.vocab_used(), options.prefix_cache_bytes != 0, "");
  runtime::TpEngine& engine = *pair.engine;
  const model::ModelDesc& card = *pair.card;
  const uint32_t len = pair.len;
  const std::string& layout = pair.layout;
  const VisionHeld vision_held = attach_vision(options, d0, a.snapshot_dir, a.vision);
  if (tokenizer.vocab_used() != card.vocab_used)
    std::print(stderr, "note: tokenizer.json defines {:d} ids, Qwen3.8's greedy argmax masks from {:d}; sampling masks "
                       "from {:d}\n",
               tokenizer.vocab_used(), card.vocab_used, tokenizer.vocab_used());
  cli::pp::PipelineEngineAdapterT<runtime::TpEngine>& engine_adapter = *pair.adapter;
  std::unique_ptr<cli::TpSlotsEngine>& slots_engine = pair.slots_engine;
  q38_stop(engine_adapter, cli::dflash::draft_stop(a.dflash), options);
  if (slots_engine) q38_cut(*slots_engine, cli::dflash::draft_stop(a.dflash), options);
  std::optional<server::LiveCost> live;   // the round costs: the table, not timed
  if (a.mtp_k > 0 || a.dflash.on) {
    if (slots_engine) {
      fixed_round_costs(live, slots_engine->adapter(0), options, options.mtp_adaptive.cost,
                        server::RowCost{a.dflash.on});
      slots_engine->set_live_costs(&*live);
    } else {
      fixed_round_costs(live, engine_adapter, options, options.mtp_adaptive.cost, server::RowCost{a.dflash.on});
    }
  }
  options.eos_ids = a.eos;
  // Pinned host memory of the one context both cards share: either card's copies reach it.
  const std::unique_ptr<PinnedAlloc> prefix_alloc =
      make_prefix_alloc(d0, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/true);
  options.parallel_desc = "tp - every layer split over 2 cards";   // the server adds ", deterministic"
  if (slots_engine) {
    options.parallel_desc += ", " + std::to_string(engine.slots()) + " sequence slots (" + layout + ")";
    cli::InPlace in = g_in_place;
    in.set_proposer = [&slots_engine](uint32_t k, bool on) { slots_engine->set_spec(on ? k : 0); };
    options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
  } else {
    reconfigure_in_place(options, engine_adapter, a.dflash.on, a.dflash_lookup);
  }
  server::Server server({tokenizer, chat_template, slots_engine ? slots_engine->adapter(0) : engine_adapter}, options,
                        slots_engine.get());
  std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
             options.host.c_str(), options.port, len);
  print_eos(a.eos);
  std::print(stderr,
             ", --parallel tp{} (crossing {}{}, prefill backend {}, chunk cap {:d}, crossings {}), mtp {}{:d}{}, lm_head "
             "{}, kv cache {}\n",
             a.auto_why.c_str(), model::tp_crossing_name(engine.crossing()),
             a.deterministic ? ", one form at every row count, the wire bf16" : "",
             runtime::prefill_backend_name(engine.prefill_backend()), engine.prefill_chunk_cap(),
             engine.prefill_overlaps() ? "on the copy engines" : "on the compute lists",
             a.mtp_auto ? "auto, max " : "", a.mtp_k,
             engine.mtp()            ? " (the head whole on each card)"
             : engine.has_drafter() ? ", DFlash drafter split over both cards"
                                     : "",
             loader::lm_head_form_name(a.lm_head), runtime::kv_cache_name(engine.kv_cache()));
  print_proposer(options, a.mtp_auto);
  cli::notice_int8_prefill(engine.prefill_backend(), card);
  return listen_until_stopped(server, options);
}

// b70-serve --parallel replica-tp (and --parallel auto with several requests on four cards) - Qwen3.8 as two
// tensor-parallel pairs of cards (cli::TpPair each) behind cli::ReplicaEngine and server::Scheduler: the requests split
// over the pairs (`a.max_num_seqs` rounded up for the first), each pair's KV page pool its own. All four cards are views of ONE
// Level Zero context, so the prefix cache's pinned host store is device-visible to every card.
int serve_tp_pairs(const TpServe& a, const std::vector<cli::CardPair>& pairs, server::Options options,
                   TokAdapter& tokenizer, TemplateAdapter& chat_template) {
  disk_namespace_tp(options);
  l0::Context root(pairs[0][0]);
  std::vector<std::unique_ptr<l0::Context>> views;   // the pairs' second and later cards
  std::vector<std::array<l0::Context*, 2>> ctx;
  for (const cli::CardPair& p : pairs) {
    l0::Context* first = ctx.empty() ? &root : views.emplace_back(std::make_unique<l0::Context>(root, p[0])).get();
    l0::Context* second = views.emplace_back(std::make_unique<l0::Context>(root, p[1])).get();
    ctx.push_back({first, second});
  }
  const bool hooked = options.prefix_cache_bytes != 0;
  std::vector<std::unique_ptr<cli::TpPair>> built;
  for (uint32_t i = 0; i < ctx.size(); ++i) {
    TpServe each = a;
    each.max_num_seqs = cli::per_pair_requests(a.max_num_seqs, uint32_t(ctx.size()));
    each.vision.bytes = cli::tower_bytes_on(i, a.vision.bytes);   // pair 0's first card's: the others plan the text
    std::print(stderr, "pair {:d} (cards {:d} and {:d}): ", i, pairs[i][0], pairs[i][1]);
    built.push_back(std::make_unique<cli::TpPair>(*ctx[i][0], *ctx[i][1], each, tokenizer.vocab_used(), hooked,
                                                  "pair " + std::to_string(i) + ": "));
  }
  const VisionHeld vision_held = attach_vision(options, root, a.snapshot_dir, a.vision);
  const model::ModelDesc& card = *built[0]->card;
  if (tokenizer.vocab_used() != card.vocab_used)
    std::print(stderr, "note: tokenizer.json defines {:d} ids, Qwen3.8's greedy argmax masks from {:d}; sampling masks "
                       "from {:d}\n",
               tokenizer.vocab_used(), card.vocab_used, tokenizer.vocab_used());
  std::vector<cli::ReplicaEngine::Card> cards;
  uint32_t requests = 0;
  for (auto& p : built) {
    const uint32_t cap = p->engine->prefill_chunk_cap();
    q38_stop(*p->adapter, cli::dflash::draft_stop(a.dflash), options);
    if (p->slots_engine) q38_cut(*p->slots_engine, cli::dflash::draft_stop(a.dflash), options);
    if (p->slots_engine) cards.push_back({nullptr, cap, p->slots_engine.get()});
    else cards.push_back({p->adapter.get(), cap, nullptr});
    requests += p->engine->slots();
  }
  cli::ReplicaEngine replica(cards, hooked, /*wide_stride=*/true, std::nullopt, uint32_t(pairs.size()));
  std::optional<server::LiveCost> live;   // the round costs: the table, not timed
  if (a.mtp_k > 0 || a.dflash.on) {
    auto& first = built[0]->slots_engine ? built[0]->slots_engine->adapter(0) : *built[0]->adapter;
    fixed_round_costs(live, first, options, options.mtp_adaptive.cost, server::RowCost{a.dflash.on});
    for (auto& p : built) {
      if (p->slots_engine) p->slots_engine->set_live_costs(&*live);
      else p->adapter->set_live_costs(&*live);
    }
  }
  options.eos_ids = a.eos;
  const std::unique_ptr<PinnedAlloc> prefix_alloc =
      make_prefix_alloc(root, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/true);
  options.parallel_desc = "replica-tp - " + std::to_string(pairs.size()) + " pairs of cards, each tp, " +
                          std::to_string(requests) + " requests at once (" + built[0]->layout + " a pair)";
  {
    cli::InPlace in = g_in_place;
    in.set_proposer = [&built, dflash = a.dflash.on](uint32_t k, bool on) {
      for (auto& p : built) {
        if (p->slots_engine) p->slots_engine->set_spec(on ? k : 0);
        else p->adapter->set_spec(on ? k : 0, false, on && dflash, false);
      }
    };
    options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
  }
  server::EngineIface& first = built[0]->slots_engine ? built[0]->slots_engine->adapter(0) : *built[0]->adapter;
  server::Server server({tokenizer, chat_template, first}, options, &replica);
  runtime::TpEngine& engine = *built[0]->engine;
  std::print(stderr, "b70-serve: {} on http://{}:{:d}, --parallel replica-tp{}: {:d} requests at once, max_len {:d}, eos ",
             options.served_model.c_str(), options.host.c_str(), options.port, a.auto_why.c_str(), requests,
             built[0]->len);
  print_eos(a.eos);
  std::print(stderr, ", prefill backend {}, mtp {}{:d}{}, lm_head {}, kv cache {}\n",
             runtime::prefill_backend_name(engine.prefill_backend()), a.mtp_auto ? "auto, max " : "", a.mtp_k,
             engine.has_drafter() ? ", DFlash drafter split over each pair" : "", loader::lm_head_form_name(a.lm_head),
             runtime::kv_cache_name(engine.kv_cache()));
  print_proposer(options, a.mtp_auto);
  cli::notice_int8_prefill(engine.prefill_backend(), card);
  return listen_until_stopped(server, options);
}

// b70-serve --parallel replica - Qwen3.8 (its slots too) on
// both cards, one runtime::Engine each (each
// card's own plan: its --max-len auto, its prefill chunk cap, MTP / lookup per --spec), behind cli::ReplicaEngine and
// server::Scheduler: two requests at once, each bitwise what it is alone on its card. Both cards are views of ONE
// Level Zero context so the prefix cache's pinned host store is device-visible to both - a
// snapshot saved by card 0 gives a prefix cache hit on card 1; nothing else crosses (no peer access is used). The refusals
// (another model, one visible card, lookup inside DFlash) ran in run(), before the device.
// --spec dflash: each card loads its own drafter beside its engine, as on one card (one slot a card).
// Replica x slots (2026-11-10; --max-num-seqs): --max-num-seqs N splits between the cards (card 0
// the odd one); a card's requests share its KV page pool (cli::settle_pool over that card's own memory), and a card with
// several is a cli::SlotsEngine behind the replica engine - N requests at once.
struct ReplicaServe {
  QwenVision vision;
  std::string snapshot_dir;
  cli::MaxLenArg max_len_arg;
  uint32_t trained = 0;
  size_t mem_reserve = 0;
  runtime::KvCache kv_cache = runtime::KvCache::Bf16;
  loader::LmHeadForm lm_head = loader::LmHeadForm::Int8;
  uint32_t mtp_k = 0;
  bool mtp_auto = false;
  bool have_pp_backend = false;
  runtime::PrefillBackend pp_backend{};
  runtime::PrefillPath pp_path;
  uint32_t pp_asked = 0;   // --prefill-chunk's rows, 0 for auto
  bool prefix_auto = true;
  uint32_t prefix_cache_gb = 0;
  std::vector<uint32_t> eos;
  uint32_t max_num_seqs = 2;
  cli::dflash::Args dflash;   // --spec dflash: a drafter on each card
  bool mtp_lookup = false;    // lookup inside MTP on each card (one request a card)
  bool dflash_lookup = false;   // lookup inside each card's DFlash drafter (one request a card)
};

int serve_replica(const ReplicaServe& a, server::Options options, TokAdapter& tokenizer,
                  TemplateAdapter& chat_template) {
  cli::require_two_devices_for_replica(l0::Context::gpu_count());
  l0::Context d0(cli::active_pair[0]);
  l0::Context d1(d0, cli::active_pair[1]);
  std::array<l0::Context*, 2> ctx{&d0, &d1};
  std::vector<std::unique_ptr<runtime::dflash::DFlashDrafter>> drafters;   // outlive the engines, as on one card
  std::vector<std::unique_ptr<runtime::Engine>> engines;
  std::vector<uint32_t> lens, caps;
  std::vector<std::string> layouts;   // per card: its slots, said
  for (uint32_t i = 0; i < 2; ++i) {
    l0::Context& c = *ctx[i];
    loader::LoadedModel model = [&] {
      StdoutToStderr redirect;
      return loader::load(c, a.snapshot_dir, cli::load_len(a.max_len_arg, a.trained),
                          /*mtp=*/a.mtp_k > 0, a.lm_head);
    }();
    model.mrope = cli::mrope_builds(a.vision.dir);   // --vision (card 1's requests too): the M-RoPE writers
    // on each card, as on one card: the head's 2-bit copy the greedy verify lists scan (without it a
    // card's verify ranked the head otherwise, and replica's ids differed from one card's).
    cli::dflash::main_candidate_head(c, model, a.mtp_k > 0);
    if (!cli::replica_architecture(model.desc->architecture))   // run() read config.json; the loader is the truth
      throw std::runtime_error("--parallel replica serves Qwen3.8 only; this checkpoint loads as " +
                               model.desc->name);
    // on this card: the drafter beside the target, before the card's plan.
    std::unique_ptr<cli::dflash::Loaded> drafter_load;
    if (a.dflash.on) drafter_load = std::make_unique<cli::dflash::Loaded>(cli::dflash::load(c, a.dflash, model));
    const runtime::DrafterPlan drafter_plan = drafter_load ? drafter_load->plan : runtime::DrafterPlan{};
    runtime::PrefillPath pf = a.pp_path;
    const uint32_t asked_cap = a.pp_asked ? runtime::prefill_chunk_cap_for(a.pp_asked, *model.desc) : 0;
    pf.chunk_cap = cli::planned_chunk_cap(asked_cap, *model.desc, a.max_len_arg);
    const uint32_t seqs = (a.max_num_seqs + 1 - i) / 2;   // card 0 the odd one
    // card 0 also runs the vision tower (card 1's requests take its features through host memory): its plan keeps
    // the tower's bytes beside the reserve; card 1's plan is the text plan
    const size_t vision = cli::tower_bytes_on(i, a.vision.bytes);
    std::vector<uint32_t> slot_lens;
    uint32_t max_len = 0;
    // a card's requests share its KV page pool, as on one card (beside a drafter too).
    runtime::PoolShape pool;
    std::print(stderr, "card {:d}: ", i);
    if (seqs > 1) {
      pool = cli::settle_pool(c, model, a.max_len_arg, seqs, a.mem_reserve, pf, a.kv_cache, drafter_plan, vision);
      max_len = uint32_t(pool.positions());
      slot_lens.assign(seqs, pool.cap);
    } else {
      max_len = cli::settle(c, model, a.max_len_arg, a.mem_reserve, pf, a.kv_cache, drafter_plan, vision);
      slot_lens = {max_len};
    }
    size_t spare = 0;   // what the plan leaves free: the prompt pass's resident slabs
    const runtime::PrefillPath settled = cli::settle_chunk_cap(c, model, max_len, a.mem_reserve, pf, a.kv_cache,
                                                               drafter_plan, asked_cap, i, 2, pool.pages != 0 ? &pool : nullptr,
                                                               &spare, vision);
    const uint32_t chunk_cap = settled.chunk_cap;
    const std::string layout = pool.pages != 0 ? std::to_string(pool.seqs) + " sharing " + std::to_string(pool.pages) +
                                                     " KV pages, one up to " + std::to_string(pool.cap)
                                               : std::to_string(max_len);
    std::print(stderr, "card {:d}: slots: {:d} ({})\n", i, slot_lens.size(), layout.c_str());
    std::unique_ptr<runtime::dflash::DFlashDrafter> drafter;
    if (drafter_load)
      drafter = std::make_unique<runtime::dflash::DFlashDrafter>(c, std::move(drafter_load->w), drafter_load->head_rows,
                                                                 max_len, a.dflash.max_k, uint32_t(slot_lens.size()));
    auto engine = std::make_unique<runtime::Engine>(c, std::move(model), max_len, /*debug_resid=*/false, a.kv_cache,
                                                    drafter.get(),
                                                    slot_lens.size() > 1 ? slot_lens : std::vector<uint32_t>{},
                                                    pool.pages);
    if (drafter) drafter->attach(*engine);
    if (a.have_pp_backend) engine->set_prefill_backend(a.pp_backend);
    engine->set_prefill_chunk_cap(chunk_cap);
    engine->set_prefill_resident_budget(spare);
    engine->prepare_prefill();
    std::print(stderr, "card {:d}: max_len {:d}, prefill chunk {:d}, {}\n", i, max_len, chunk_cap,
               engine->memory_line().c_str());
    lens.push_back(slot_lens[0]);
    caps.push_back(chunk_cap);
    layouts.push_back(layout);
    drafters.push_back(std::move(drafter));
    engines.push_back(std::move(engine));
  }
  const VisionHeld vision_held = attach_vision(options, d0, a.snapshot_dir, a.vision);
  options.eos_ids = a.eos;
  // The prefix store: one pinned allocation in the shared context, sized after both loads.
  const std::unique_ptr<PinnedAlloc> prefix_alloc =
      make_prefix_alloc(d0, a.prefix_auto, a.prefix_cache_gb, options, /*two_cards=*/true);
  // The prompt's cut is the serial server's: hooked (every chunk ends at a stride end) when the cache is on. A card
  // with one slot is today's EngineAdapter; one with several, the SlotsEngine (an EngineAdapter per slot).
  const bool hooked = options.prefix_cache_bytes != 0;
  // lookup inside DFlash needs one request a card (no slots), as on one card.
  bool slots_none = true;
  for (const auto& e : engines) slots_none = slots_none && e->slots() == 1;
  // a drafter's block of 16: K 8..15 where each card's engine built its 16-row list, else up to 7
  const uint32_t dflash_k = a.dflash.on ? std::min(a.dflash.max_k, engines[0]->max_draft()) : 0;
  if (a.dflash.on) options.mtp_adaptive.max_k = dflash_k;
  options.spec_dflash_lookup = a.dflash_lookup && slots_none;
  std::vector<std::unique_ptr<EngineAdapter>> adapters;
  std::vector<std::unique_ptr<cli::SlotsEngine>> slots_engines;
  std::vector<cli::ReplicaEngine::Card> cards;
  uint32_t requests = 0;
  for (size_t i = 0; i < engines.size(); ++i) {
    runtime::Engine& e = *engines[i];
    if (e.slots() > 1) {
      slots_engines.push_back(
          std::make_unique<cli::SlotsEngine>(e, tokenizer.vocab_used(), a.dflash.on ? dflash_k : a.mtp_k,
                                             false, hooked, runtime::Engine::kMaxRows, a.dflash.on));
      q38_cut(*slots_engines.back(), cli::dflash::draft_stop(a.dflash), options);
      cards.push_back({nullptr, caps[i], slots_engines.back().get()});
    } else {
      adapters.push_back(std::make_unique<EngineAdapter>(e, tokenizer.vocab_used(),
                                                         a.dflash.on ? dflash_k : a.mtp_k, false,
                                                         a.dflash.on, a.dflash_lookup && slots_none));
      q38_stop(*adapters.back(), cli::dflash::draft_stop(a.dflash), options);
      cards.push_back({adapters.back().get(), caps[i], nullptr});
    }
    requests += e.slots();
  }
  cli::ReplicaEngine replica(cards, hooked, /*wide_stride=*/true);
  std::optional<server::LiveCost> live;   // the round costs: the table, not timed
  if (a.mtp_k > 0 || a.dflash.on) {
    const server::RowCost rp{a.dflash.on};
    EngineAdapter& first = adapters.empty() ? slots_engines[0]->adapter(0) : *adapters[0];
    fixed_round_costs(live, first, options, options.mtp_adaptive.cost, rp);
    for (auto& a : adapters) a->set_live_costs(&*live);
    for (auto& s : slots_engines) s->set_live_costs(&*live);
  }
  options.spec_mtp_lookup = a.mtp_lookup;   // (beside slots too)
  // The serial server's view (startup line, refusals): card 0's engine - its slot 0's adapter when it has slots.
  server::EngineIface& first = cards[0].engine != nullptr ? *cards[0].engine : slots_engines[0]->adapter(0);
  options.parallel_desc = "replica - one copy of the model per card, " + std::to_string(requests) + " requests at once";
  if (!slots_engines.empty())
    options.parallel_desc += " (card 0 " + layouts[0] + ", card 1 " + layouts[1] + ")";
  {
    cli::InPlace in = g_in_place;
    in.set_proposer = [&adapters, &slots_engines, dflash = a.dflash.on, lookup = options.spec_dflash_lookup](uint32_t k,
                                                                                                          bool on) {
      for (auto& e : adapters) e->set_spec(on ? k : 0, false, on && dflash, on && lookup);
      for (auto& s : slots_engines) s->set_spec(on ? k : 0);
    };
    options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
  }
  server::Server server({tokenizer, chat_template, first}, options, &replica);
  std::print(stderr, "b70-serve: {} on http://{}:{:d}, --parallel replica: {:d} requests at once, max_len {:d} / {:d}, eos ",
             options.served_model.c_str(), options.host.c_str(), options.port, requests, lens[0], lens[1]);
  print_eos(a.eos);
  std::print(stderr, ", prefill backend {}, mtp {}{:d}, lm_head {}, kv cache {}\n",
             runtime::prefill_backend_name(engines[0]->prefill_backend()), a.mtp_auto ? "auto, max " : "", a.mtp_k,
             loader::lm_head_form_name(a.lm_head), runtime::kv_cache_name(engines[0]->kv_cache()));
  print_proposer(options, a.mtp_auto);
  cli::notice_int8_prefill(engines[0]->prefill_backend(), *engines[0]->model().desc);
  if (options.spec_mtp_lookup)   // MTP prompt lookup on each card, one card's lines
    std::print(stderr,
               "spec mtp: prompt lookup inside MTP on each card - ENTER a match of >= {:d} ids, STAY while a verify "
               "keeps >= {:d} (and a match of >= {:d} remains), K {:d} lookup drafts; long runs in one {:d}-row verify on "
               "card 0 {}, card 1 {}\n",
               server::LookupInDFlash::kEnterMatch, server::LookupInDFlash::kStayAccepted,
               server::LookupInDFlash::kStayMatch, a.mtp_k, runtime::Engine::kWideK + 1,
               engines[0]->wide_built() ? "yes" : "no", engines[1]->wide_built() ? "yes" : "no");
  for (uint32_t i = 0; a.dflash.on && i < 2; ++i) {   // each card's drafter policy line, as on one card
    std::print(stderr, "card {:d}: spec dflash: {} drafter, K <= {:d}, ", i, loader::draft_format_name(a.dflash.format),
               a.dflash.max_k);
    print_cost_table(options.mtp_adaptive.cost);
  }
  return listen_until_stopped(server, options);
}

int run(int argc, char** argv) {
  std::string path;
  Flags f;
  if (!cli::flags::parse(argc, argv, f, path, usage)) {
    usage();
    return 0;
  }
  cli::refuse_dropped_model(path);
  const size_t m5_ram_budget = cli::mistral5::ram_budget_bytes(f.ram_gb.value);
  if (f.ram_gb.given && !cli::mistral5::is_mistral5(path))
    throw std::invalid_argument("--ram-gb requires a Mistral 5 checkpoint");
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
  // d1-Omni-2B and d1-2B answer on their own routes, which record no trace
  if (!f.otlp_traces_endpoint.empty() && cli::d1::is_d1(path))
    throw std::runtime_error("--otlp-traces-endpoint: d1-Omni-2B and d1-2B serve their own routes, which export no "
                             "traces; drop it (--metrics works)");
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
  options.api_key = server::api_key_setting(f.api_key.given ? std::optional(f.api_key.value) : std::nullopt,
                                            std::getenv("B70_API_KEY"));
  options.mtp_adaptive.fixed = f.spec_fixed_k;
  const uint32_t pp_asked = cli::prefill_chunk_asked(f.prefill_chunk);
  options.prefill_chunk = pp_asked;
  cli::MaxLenArg max_len_arg = cli::parse_max_len(f.max_len);
  runtime::KvCache kv_cache = f.kv_cache.empty() ? runtime::default_kv_cache() : cli::parse_kv_cache_arg(f.kv_cache);
  // The zero-config cleanup: the engine decides these - the device memory the plan
  // leaves free (runtime::kDefaultReserveGb), the int8 lm_head (every served model), the request
  // queue (server::Options::queue_depth, unless --max-queued-requests sets it) and the served name (cli::served_name,
  // from the model).
  const size_t mem_reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  const loader::LmHeadForm lm_head = loader::LmHeadForm::Int8;
  const bool have_pp_backend = f.prefill_backend.given;
  // system RAM, not VRAM; auto by default (cli/prefix_cache_size.h).
  const bool prefix_auto = f.prefix_cache_gb == "auto";
  const uint32_t prefix_cache_gb = prefix_auto ? 0 : cli::flags::parse_u32("--prefix-cache-gb", f.prefix_cache_gb);
  // the d1 route (cli/d1_serve.h: d1-Omni-2B, d1-2B) reads text ids in one pass: the image flags would do nothing
  // there, so they are refused before anything is set up.
  const bool d1 = cli::d1::is_d1(path);
  if (d1 && f.request_timeout != 0)
    throw std::runtime_error("--request-timeout: d1-Omni-2B and d1-2B answer each request in one pass, with no partial "
                             "output to end early on; drop the flag");
  if (d1 && (f.vision != "off" || f.vision_max_pixels.given || f.vision_min_pixels.given))
    throw std::runtime_error("--vision: d1-Omni-2B and d1-2B answer on text ids and read no images; drop the --vision "
                             "flags");
  // --prefix-cache-disk: the directory and its cap are checked before the model loads.
  if (f.prefix_cache_disk.empty() && f.prefix_cache_disk_gb != "auto")
    throw std::runtime_error("--prefix-cache-disk-gb caps the disk tier, which is off without --prefix-cache-disk; "
                             "give --prefix-cache-disk DIR with it, or drop it");
  if (!f.prefix_cache_disk.empty()) {
    if (!prefix_auto && prefix_cache_gb == 0)
      throw std::runtime_error("--prefix-cache-disk needs the prefix cache in RAM - its entries reach the disk from it and come "
                               "back through it; give --prefix-cache-gb auto or N, or drop --prefix-cache-disk");
    if (const std::string why = server::disk_dir_problem(f.prefix_cache_disk); !why.empty()) throw std::runtime_error(why);
    std::string dir = std::filesystem::absolute(f.prefix_cache_disk).lexically_normal().string();
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    const uint64_t free_bytes = server::disk_free_bytes(dir), held = server::disk_held_bytes(dir);
    uint64_t cap = 0;
    if (f.prefix_cache_disk_gb == "auto") {
      cap = server::auto_disk_cap(free_bytes, held);
      if (cap == 0)
        throw std::runtime_error(std::format("--prefix-cache-disk: {} has {:.1f} GB free and holds {:.1f} GB of entries; free "
                                             "space there, name another directory, or set --prefix-cache-disk-gb N",
                                             dir, double(free_bytes) / 1e9, double(held) / 1e9));
      options.prefix_disk.cap_why =
          cap == server::kAutoDiskCapMax
              ? std::format("auto: {:d} GiB at most, of the {:.0f} GB the filesystem can give it",
                            server::kAutoDiskCapMax >> 30, double(free_bytes + held) / 1e9)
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
    if (const std::string why = server::disk_dir_lock(dir); !why.empty()) throw std::runtime_error(why);
    options.prefix_disk.dir = dir;
    options.prefix_disk.cap_bytes = size_t(cap);
    // The checkpoint as resolved (an HF repo id becomes its snapshot, whose path names the revision), its files (a
    // local directory keeps its path when weights are exported into it again) and what else changes the numbers an
    // entry holds.
    const std::string snapshot = loader::resolve_snapshot(path);
    options.prefix_disk.model = std::filesystem::weakly_canonical(snapshot).string();
    options.prefix_disk.model += std::format(" files {:016x}", server::disk_snapshot_hash(snapshot));
    if (f.prefill_backend.given)
      options.prefix_disk.model += std::string(" prefill-backend ") + common::enum_name(f.prefill_backend.value);
    if (f.layers.given) options.prefix_disk.model += " layers " + f.layers.value;
    // The build: another build may compute other numbers for the same ids, so its entries go to a namespace of their
    // own and an upgrade needs no cleanup: this build's files age out under the cap.
    options.prefix_disk.model += std::format(" build {:016x}", server::disk_build_hash(kernels::kernel_dir()));
  }
  std::string spec_arg = cli::parse_spec(f.spec);
  uint32_t spec_max = f.spec_max.value;
  const bool have_spec_max = f.spec_max.given;
  cli::dflash::Args dflash;   // --spec dflash's drafter (--draft-model)
  dflash.model = f.draft_model.value;
  dflash.have_model = f.draft_model.given;
  cli::PipelineArgs pipe{.mode = f.parallel};
  if (f.max_num_seqs.value == 0) throw std::runtime_error("--max-num-seqs 0 would serve no request");
  uint32_t max_num_seqs = f.max_num_seqs.value;
  const bool have_max_num_seqs = f.max_num_seqs.given;
  // Qwen3.8-Flash-Next only - its development mode (--layers N|auto until the full model fits).
  const bool have_q4_layers = f.layers.given, q4_layers_auto = have_q4_layers && f.layers.value == "auto";
  const uint32_t q4_layers = have_q4_layers && !q4_layers_auto ? cli::flags::parse_u32("--layers", f.layers.value) : 0;
  if (have_q4_layers && !q4_layers_auto && q4_layers == 0) throw std::runtime_error("--layers 0 would load no layer");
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
      return server::export_digest(loader::resolve_snapshot(path));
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
        {"layers", given(f.layers)},
        {"spec", f.spec},
        {"spec-max", given(f.spec_max)},
        {"spec-fixed-k", f.spec_fixed_k ? "true" : "false"},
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
    g_loading = &loading;
  }
  // --session-record: set the recorder up before the device (the directory and its refusals first, as the
  // device-free refusals above), then one startup line.
  if (f.session_record || f.session_lookup) {
    const std::string snap = loader::resolve_snapshot(path);
    const std::string vocab = server::SessionRecord::vocab_id(snap + "tokenizer.json");
    if (f.session_record)
      options.session_recorder = std::make_shared<server::SessionRecord>(vocab, path);
    if (f.session_lookup) {
      options.session_lookup = std::make_shared<server::SessionLookup>(vocab,
          [tok = std::shared_ptr<tok::Tokenizer>{}, path = snap + "tokenizer.json"](const std::string& text) mutable {
            if (!tok) tok = std::make_shared<tok::Tokenizer>(path);
            return tok->encode(text, false, /*replace_invalid_utf8=*/true);
          });
    } else {
      const auto& recorder = *options.session_recorder;
      std::print(stderr, "session record: recording to {} ({:d} sessions, {:.1f} MB)\n", recorder.dir(),
                 recorder.sessions(), recorder.recording_bytes() / 1e6);
    }
  }
  // --deterministic: the prefix cache's answers computed again by the prompt pass (every chat model), Qwen3.8-27B's
  // prompt pass row-invariant and Inkling's deep verify on the row attention; d1 has no prefix cache
  if (f.deterministic && d1)
    throw std::runtime_error("--deterministic: " + options.served_model + " keeps no prefix cache - drop the flag");
  // and the l0-int8 prompt pass's int8 linears at every chunk size, so its passes also cut and restore on the 64-grid
  // (prefill::prefill_grid; `l0` holds the grid without the flag)
  runtime::prefill::set_prefill_row_invariant(f.deterministic);
  // d1-Omni-2B and d1-2B answer at slot rows in one pass: their own routes, none of the chat server's.
  if (d1) {
    // its pass is one call a request: the stop waits for the one running; a signal before it listens (the load) exits
    const cli::StopOnSignal on_signal([](int sig) {
      if (httplib::Server* svr = g_d1.load()) svr->stop();
      else _exit(128 + sig);
    });
    return cli::d1::serve(path, cli::d1::w8a8(f.prefill_backend.given, f.prefill_backend.value), options.served_model,
                          options.host, options.port, options.metrics,
                          f.max_queued_requests.given ? std::optional<uint32_t>(f.max_queued_requests.value)
                                                      : std::nullopt, options.api_key, [] {
      if (g_loading != nullptr) g_loading->stop();
      g_loading = nullptr;
    }, g_d1);
  }
  if (f.stream_bf16.given) {
    if (f.stream_bf16.value != "auto" && f.stream_bf16.value != "serial")
      throw std::runtime_error("--stream-bf16 expects auto or serial");
    const bool overlap = f.stream_bf16.value == "auto";
    if (f.spec != "auto" && f.spec != "off" && f.spec != "mtp")
      throw std::runtime_error("--stream-bf16 supports --spec auto, mtp, or off");
    if (!overlap && f.spec == "mtp")
      throw std::runtime_error("--stream-bf16 serial does not support --spec mtp; use --stream-bf16 auto or --spec off");
    const runtime::KvCache bf16_kv =
        f.kv_cache.empty() ? runtime::default_kv_cache() : cli::parse_kv_cache_arg(f.kv_cache);
    if (max_num_seqs != 1 || (f.parallel != cli::Parallel::Auto && f.parallel != cli::Parallel::One) ||
        f.draft_model.given || f.layers.given || f.prefill_chunk.given || f.session_lookup ||
        !f.weights_cache.empty() || f.host_experts != runtime::qwen4exp::CpuExperts::Mode::Adaptive ||
        f.n_gram_location.given || f.ple_table.given ||
        (have_pp_backend && f.prefill_backend.value != runtime::PrefillBackend::L0) || bf16_kv != runtime::KvCache::Bf16 ||
        !f.prefix_cache_disk.empty() || f.prefix_split_last)
      throw std::runtime_error("--stream-bf16 runs all 64 layers on one card, one request, --spec auto|mtp|off, "
                               "--prefill-backend l0, --kv-cache bf16, in-memory prefix cache only, no external drafter");
    const bool want_spec = overlap && f.spec != "off";
    const uint32_t spec_k = have_spec_max
                                ? std::min(f.spec_max.value, runtime::prefill::Bf16Engine::kMaxVerifyDrafts)
                                : runtime::prefill::Bf16Engine::kDefaultMtpK;
    const auto snap = loader::resolve_snapshot(path);
    const auto len = cli::parse_max_len(f.max_len);
    const auto trained = loader::trained_context(snap);
    cli::check_before_load(len, trained, true);
    TokAdapter tokenizer(snap + "tokenizer.json");
    TemplateAdapter chat_template(snap);
    (void)cli::hardware_gate();
    l0::Context ctx(0);
    const auto available = cli::host_memory().available;
    const uint32_t cache = prefix_auto ? uint32_t(available >= 6 * cli::kGiB) : prefix_cache_gb;
    if (cache && (size_t(cache) + 4) * cli::kGiB > available)
      throw std::runtime_error("--prefix-cache-gb leaves less than 4 GiB for BF16 staging and the OS");
    const auto plan = runtime::prefill::bf16_plan(len.value, trained, ctx.memory_bytes(),
                                                  available - cache * cli::kGiB, want_spec, overlap);
    std::print(stderr, "Qwen3.8-27B BF16: context {}, fixed device memory {:.3f} GB, body budget {:.3f} GB\n",
               plan.max_len, plan.fixed / 1e9, plan.gpu_budget / 1e9);
    runtime::prefill::Bf16Engine engine(ctx, snap, plan, overlap, want_spec);
    cli::Bf16Adapter adapter(engine, tokenizer.vocab_used(), want_spec ? spec_k : 0);
    const auto prefix_alloc = make_prefix_alloc(ctx, false, cache, options, false);
    options.eos_ids = eos_ids(snap);
    options.sampling_defaults = generation_defaults(snap, f);
    options.chat_format = server::ChatFormat::for_model_type("qwen3_5");
    options.parallel_desc = overlap ? (runtime::prefill::cpu_has_avx512_bf16()
                                           ? "1 card, packed3 BF16 + AVX-512 hybrid"
                                           : "1 card, packed3 BF16 hybrid")
                                    : "1 card, streamed BF16";
    if (want_spec) {
      options.mtp_adaptive.fixed = true;  // always draft full K since verify(M<=8) costs ~0% extra!
      options.spec_mtp_lookup = engine.has_mtp();
      options.spec_lookup = !engine.has_mtp();
    }
    options.discard_generation = true;
    server::Server server({tokenizer, chat_template, adapter}, options);
    return listen_until_stopped(server, options);
  }
  // Inkling 2 Mini (model_type inkling2_loop) has its own flags' rules, its engine and its modes (one card,
  // replica) - dispatched before the Qwen family's.
  if (cli::inkling2::is_inkling2(path)) return serve_inkling(path, f, options);
  if (cli::mistral5::is_mistral5(path)) {
    const std::string snap = loader::resolve_snapshot(path, "params.json");
    TokAdapter tokenizer(snap + "tekken.json");
    cli::mistral5::Mistral5TemplateAdapter chat_template;
    (void)cli::hardware_gate();
    l0::Context ctx(0);
    const cli::MaxLenArg max_len_arg = cli::parse_max_len(f.max_len);
    const uint32_t max_len = max_len_arg.is_auto ? 8192u : max_len_arg.value;
    // On <=16 GB cards (e.g. Arc B580 12 GB), int4 dense weights free 1.56 GB VRAM for ~476 extra hot experts.
    const model::M5DenseWeights dw =
        ctx.memory_bytes() <= (16ULL << 30) ? model::M5DenseWeights::Int4 : model::M5DenseWeights::Int8;
    const std::string prof_path = std::filesystem::exists(snap + "m5_profile.bin") ? (snap + "m5_profile.bin") : "";
    const auto desc = loader::mistral5_checkpoint_desc(snap);
    const bool auto_mtp = f.spec == "auto" && desc.mtp_layers == 1 && desc.mtp_depth == 3 &&
                          desc.mtp_is_moe && desc.mtp_shortcut_moe;
    auto opt = cli::mistral5::options(auto_mtp ? "mtp" : f.spec, have_spec_max ? spec_max : 3, pp_asked,
                                     f.prefill_backend.value == runtime::PrefillBackend::L0Int8,
                                     f.m5_int8_gate, f.m5_int4_head, f.m5_cpu_threads, f.m5_funnel_head);
    const uint32_t cache_gb = prefix_auto ? 1u : prefix_cache_gb;
    opt.prefix_bytes = size_t(cache_gb) << 30;
    if (auto_mtp && !model::plan_mistral5(desc, max_len, ctx.memory_bytes(), 1500ULL << 20,
                                           m5_ram_budget ? m5_ram_budget : cli::host_memory().available, dw, opt).fits)
      opt.drafts = 0;
    options.mtp_auto = false;
    options.prefix_split_last = f.prefix_split_last;
    options.prefix_disk.model += std::format(" mistral5:{}:{}:{}:{}:{}:{}", model::m5_dense_weights_name(dw),
                                             opt.int4_head, opt.funnel_head, opt.int8_gate, opt.cpu_threads, opt.drafts);
    loader::Mistral5LoadedModel model = [&] {
      StdoutToStderr redirect;
      return loader::load_mistral5(ctx, snap, max_len, dw, m5_ram_budget, 0, prof_path, opt);
    }();
    runtime::mistral5::Mistral5Engine engine(ctx, std::move(model), max_len);
    auto prefix_alloc = make_prefix_alloc(ctx, false, cache_gb, options, false);
    cli::mistral5::Mistral5EngineAdapter engine_adapter(engine, tokenizer.vocab_used(), f.spec_fixed_k);
    options.eos_ids = {2u};
    server::Sampling defaults;
    defaults.greedy = false;
    defaults.temperature = 0.7f;
    defaults.top_p = 0.95f;
    options.sampling_defaults = defaults;
    options.chat_format = server::ChatFormat::mistral5();
    options.queue_depth = 16;
    options.parallel_desc = "1 card + CPU AVX-512 hybrid";
    server::Server server({tokenizer, chat_template, engine_adapter}, options);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos [2], Mistral 5 ({}, dense={})\n",
               options.served_model.c_str(), options.host.c_str(), options.port, max_len, options.chat_format.name(),
               model::m5_dense_weights_name(dw));
    return listen_until_stopped(server, options);
  }
  if (cli::qwen3::is_qwen3(path)) {
    const uint32_t q3_slots = have_max_num_seqs ? max_num_seqs : 1u;
    if (q3_slots == 0 || q3_slots > runtime::qwen3::kMaxBatchM)
      throw std::runtime_error("--max-num-seqs " + std::to_string(q3_slots) + ": Qwen3-8B supports 1.." +
                               std::to_string(runtime::qwen3::kMaxBatchM) + " concurrent slots");
    const runtime::KvCache q3_kv =
        f.kv_cache.empty() ? runtime::default_kv_cache() : cli::parse_kv_cache_arg(f.kv_cache);
    if ((f.parallel != cli::Parallel::Auto && f.parallel != cli::Parallel::One) ||
        (f.spec != "auto" && f.spec != "off") ||
        f.draft_model.given || f.layers.given || f.prefill_chunk.given || f.session_lookup ||
        !f.weights_cache.empty() || f.host_experts != runtime::qwen4exp::CpuExperts::Mode::Adaptive ||
        f.n_gram_location.given || f.ple_table.given ||
        (have_pp_backend && f.prefill_backend.value != runtime::PrefillBackend::L0) || q3_kv != runtime::KvCache::Bf16 ||
        !f.prefix_cache_disk.empty() || f.prefix_split_last)
      throw std::runtime_error("Qwen3-8B runs all 36 layers on one card with --spec off, --prefill-backend l0, "
                               "--kv-cache bf16, in-slot prompt KV reuse, and no external drafter");
    const std::string snap = loader::resolve_snapshot(path);
    const model::Qwen3Desc pre = loader::qwen3_checkpoint_desc(snap, 0);
    const loader::LmHeadForm lm_form =
        pre.lm_head_kind == model::WeightKind::Int4 ? loader::LmHeadForm::Checkpoint : loader::LmHeadForm::Int8;
    const model::WeightKind active_lm =
        lm_form == loader::LmHeadForm::Int8 ? model::WeightKind::Int8 : pre.lm_head_kind;
    const std::vector<uint32_t> eos = eos_ids(snap);
    const server::Sampling defaults = generation_defaults(snap, f);
    TokAdapter tokenizer(snap + "tokenizer.json");
    TemplateAdapter chat_template(snap);
    (void)cli::hardware_gate();
    l0::Context ctx(0);
    const cli::MaxLenArg max_len_arg = cli::parse_max_len(f.max_len);
    const uint32_t max_len =
        cli::qwen3::settle_max_len(pre, active_lm, ctx.memory_bytes(), max_len_arg, true, q3_slots);
    loader::Qwen3LoadedModel model = [&] {
      StdoutToStderr redirect;
      return loader::load_qwen3(ctx, snap, max_len, lm_form, 0);
    }();
    runtime::qwen3::Qwen3Engine engine(ctx, std::move(model), max_len, q3_slots);
    cli::qwen3::Qwen3EngineAdapter engine_adapter(engine, tokenizer.vocab_used());
    cli::qwen3::Qwen3BatchAdapter batch_adapter(engine, tokenizer.vocab_used());
    options.eos_ids = eos;
    options.sampling_defaults = defaults;
    options.chat_format = server::ChatFormat::for_model_type("qwen3");
    options.reuse_prompt_kv = prefix_auto || prefix_cache_gb != 0;
    options.queue_depth = 32;
    options.parallel_desc = q3_slots > 1 ? ("1 card, " + std::to_string(q3_slots) + " batched slots") : "1 card";
    server::Server server({tokenizer, chat_template, engine_adapter}, options, q3_slots > 1 ? &batch_adapter : nullptr);
    std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, slots {:d}, eos ", options.served_model.c_str(),
               options.host.c_str(), options.port, max_len, q3_slots);
    print_eos(eos);
    std::print(stderr, ", Qwen3-8B ({} chat format), prefill chunk {:d}, flash attention, kv cache bf16\n",
               options.chat_format.name(), runtime::qwen3::kPfC);
    return listen_until_stopped(server, options);
  }
  // the Qwen4 family's several requests: its own rule, before the Qwen family's.
  const bool is_q4 = cli::qwen4exp::is_qwen4exp(path);
  // --vision: the Qwen family's one tower (runtime/vision/vision_tower.h: Qwen3.8-27B, Qwen3.8-Flash-Next,
  // Qwen4-35B-A3B; Inkling 2 Mini's own is serve_inkling's).
  if (f.vision == "off" && f.vision_max_pixels.given)
    throw std::runtime_error("--vision-max-pixels sizes the vision tower, which is off: add --vision on");
  if (f.vision == "off" && f.vision_min_pixels.given)
    throw std::runtime_error("--vision-min-pixels sets the vision tower's smallest image, and the tower is off: add "
                             "--vision on");
  if (f.vision_min_pixels.given && f.vision_min_pixels.value == 0)
    throw std::runtime_error("--vision-min-pixels 0 is no image size: give the smallest image in pixels (at least one "
                             "image token's 1,024), or drop the flag for the checkpoint's own");
  if (f.vision_min_pixels.given && f.vision_min_pixels.value > f.vision_max_pixels.value)
    throw std::runtime_error("--vision-min-pixels " + std::to_string(f.vision_min_pixels.value) +
                             " is above --vision-max-pixels " + std::to_string(f.vision_max_pixels.value) +
                             ", the largest image; lower it or raise --vision-max-pixels");
  // the checkpoint whose tower and image processor run (empty: none, the default), checked before the device
  std::string vision_dir;
  if (f.vision != "off") {
    std::string dir;
    bool has = false;
    try {
      dir = loader::resolve_snapshot(f.vision == "on" ? path : f.vision);
      has = runtime::vision::has_vision(dir);
    } catch (const std::exception& error) {
      throw std::runtime_error("--vision " + f.vision + ": " + error.what());
    }
    if (!has)
      throw std::runtime_error("--vision " + f.vision + ": " + dir + " holds no vision tower (model.visual.*); give " +
                               "--vision the served model's own release (its Hugging Face repo id), which does");
    // the tower's rows are the served model's embedding rows: its width, its image token and its M-RoPE, before the
    // device
    const std::string model_dir = f.vision == "on" ? dir : loader::resolve_snapshot(path);
    cli::VisionSide::check_width("--vision " + f.vision, dir, model_dir);
    (void)image_token_id("--vision " + f.vision, model_dir, dir);
    check_mrope("--vision " + f.vision, model_dir);
    vision_dir = dir;
    if (!options.prefix_disk.dir.empty())
      options.prefix_disk.model += cli::VisionSide::cache_identity(vision_dir, f.vision_max_pixels.value,
                                                                   f.vision_min_pixels.value);
  }
  const bool q4_seqs = max_num_seqs > 1 && is_q4;
  if (q4_seqs) cli::qwen4exp::check_seqs(pipe, max_num_seqs, cli::qwen4exp::model_name(path));
  else max_num_seqs = cli::check_max_num_seqs(pipe, max_num_seqs, have_max_num_seqs);
  // --max-num-seqs above 1: Qwen3.8 only, by name, before any device or
  // weight file.
  std::string architecture, name;
  bool config_read = false;
  if (!q4_seqs && (pipe.replica() || pipe.tp() || pipe.pairs() || max_num_seqs > 1)) {
    try {
      const std::string snap = loader::resolve_snapshot(path);
      if (std::ifstream cf(snap + "config.json"); cf) {
        config_read = true;
        std::stringstream cs;
        cs << cf.rdbuf();
        const nlohmann::json cj = nlohmann::json::parse(cs.str(), nullptr, /*allow_exceptions=*/false);
        if (cj.is_object() && cj.contains("architectures") && cj.at("architectures").is_array() &&
            !cj.at("architectures").empty() && cj.at("architectures").at(0).is_string())
          architecture = cj.at("architectures").at(0).get<std::string>();
        if (cj.is_object()) name = cj.value("model_type", std::string());
      }
    } catch (const std::exception&) {
    }
    if (name.empty() && config_read) name = "this checkpoint (its config.json names no architecture or model_type)";
    if (!architecture.empty()) {
      try {
        name = model::desc_for_architecture(architecture).name;
      } catch (const std::exception&) {
        name = (name.empty() ? std::string("this model") : name) + " (" + architecture + ")";
      }
    }
    if (pipe.replica()) {
      if (!is_q4) cli::check_replica_model(architecture, name);   // the Qwen4 family's replica: its own flow
    } else if (pipe.tp() || pipe.pairs()) {
      if (!is_q4) cli::check_tp_model(architecture, name);   // Flash-Next's tp: its own flow
    } else if (!cli::slots_architecture(architecture))
      throw std::runtime_error("--max-num-seqs above 1 is built for Qwen3.8 (its sequence slots); " +
                               (name.empty() ? std::string("this checkpoint (no readable config.json)") : name) +
                               " serves one request at a time - drop --max-num-seqs");
  }
  const bool parallel_given = pipe.given();
  if (have_q4_layers && !is_q4)
    throw std::runtime_error("--layers belongs to Qwen3.8-Flash-Next (model_type qwen4_exp); this checkpoint "
                             "is not one");
  const runtime::PrefillBackend pp_backend = f.prefill_backend.value;
  // l0-int8 on a dense model runs on the int8 context (the KV cache), turned on here.
  const bool int8_dense = have_pp_backend && pp_backend == runtime::PrefillBackend::L0Int8 &&
                          cli::int8_context_model(path);
  if (have_pp_backend) kv_cache = cli::int8_pass_kv(pp_backend, int8_dense, f.kv_cache, kv_cache);
  // Qwen3.8-Flash-Next's device-free refusals and its tokenizer hold (a file read) run before the hardware gate, in
  // serve_qwen4exp's order (cli/qwen4exp_serve.h), so a plain run sees them first.
  if (is_q4) {
    cli::qwen4exp::DecodeArgs q4a{};
    q4a.path = path;
    q4a.layers_auto = q4_layers_auto;
    q4a.pipe = pipe;
    q4a.lm_head = lm_head;
    q4a.kv8 = kv_cache == runtime::KvCache::Int8;
    q4a.pp_backend_given = have_pp_backend;
    q4a.pp_backend = pp_backend;
    cli::qwen4exp::check_args(q4a);
    cli::qwen4exp::check_tokenizer(loader::resolve_snapshot(path) + "tokenizer.json");
  }
  if (!options.log_requests_dir.empty()) std::filesystem::create_directories(options.log_requests_dir);
  std::optional<cli::Hardware> hardware;
  std::optional<Qwen4ExpFiles> q4_files;
  const auto get_hardware = [&]() -> const cli::Hardware& {
    if (!hardware) hardware = cli::hardware_gate();
    return *hardware;
  };
  // Qwen3.8-Flash-Next on one visible card: refused before anything is read or opened (cli::qwen4exp::is_flash_next)
  const bool flash_next = is_q4 && cli::qwen4exp::is_flash_next(path);
  if (flash_next && get_hardware().cards < 2)
    throw std::runtime_error(std::string(cli::qwen4exp::kFlashNextTwoCards) + " (one card visible)");

  const auto host_experts = f.host_experts;
  if (host_experts != runtime::qwen4exp::CpuExperts::Mode::Adaptive && !is_q4)
    throw std::runtime_error(cli::qwen4exp::host_experts_refusal(common::enum_name(host_experts)));
  const auto& n_gram = cli::qwen4exp::n_gram_location(f.n_gram_location, f.ple_table);
  const auto ple_table = n_gram.value;
  if (n_gram.given && !is_q4) throw std::runtime_error(cli::qwen4exp::ple_table_refusal(common::enum_name(ple_table)));
  if (!f.weights_cache.empty() && !is_q4)   // the others load in 10-20 s, little of it repack
    std::print(stderr, "--weights-cache: only Qwen3.8-Flash-Next's load reads repacked weights from it; ignored for this "
               "model\n");
  // A path that does not resolve is the Qwen family here: every flag refusal below keeps its order, and the
  // snapshot's own error comes after them.
  std::string model_type, q_snap, q_arch;
  if (!is_q4) {
    try {
      q_snap = loader::resolve_snapshot(path);
    } catch (const std::exception&) {
    }
    if (std::ifstream cf(q_snap + "config.json"); !q_snap.empty() && cf) {
      std::stringstream cs;
      cs << cf.rdbuf();
      const nlohmann::json cj = nlohmann::json::parse(cs.str(), nullptr, /*allow_exceptions=*/false);
      if (cj.is_object()) model_type = cj.value("model_type", std::string());
      if (cj.is_object() && cj.contains("architectures") && cj.at("architectures").is_array() &&
          !cj.at("architectures").empty() && cj.at("architectures").at(0).is_string())
        q_arch = cj.at("architectures").at(0).get<std::string>();
    }
  }
  struct QwenFiles {
    std::string snapshot_dir;
    std::vector<uint32_t> eos;
    uint32_t trained;
    const model::ModelDesc& desc;
    TokAdapter tokenizer;
    TemplateAdapter chat_template;

    QwenFiles(const std::string& snap, std::vector<uint32_t> ids, uint32_t cap, const model::ModelDesc& model)
        : snapshot_dir(snap), eos(std::move(ids)), trained(cap), desc(model), tokenizer(snap + "tokenizer.json"),
          chat_template(snap) {}
  };
  std::optional<QwenFiles> qwen_files;
  const auto prepare_qwen = [&] {
    if (qwen_files) return;
    const std::string snap = loader::resolve_snapshot(path);
    auto eos = eos_ids(snap);
    const uint32_t trained = loader::trained_context(snap);
    cli::check_before_load(max_len_arg, trained, /*require_quantum=*/true);
    const auto& desc = loader::check_checkpoint(snap, cli::load_len(max_len_arg, trained), pipe.tp() || pipe.pairs());
    qwen_files.emplace(snap, std::move(eos), trained, desc);
  };
  // --spec auto = the MTP head; on Qwen3.8 the DFlash 2 drafter instead when its snapshot is in the HF cache (the
  // packed int4 export, else the bf16 release) and a card serves at most kDflashSlots requests, as Inkling's auto.
  uint32_t per_card = pipe.replica() || pipe.pairs() ? max_num_seqs / 2 + max_num_seqs % 2 : max_num_seqs;
  bool auto_dflash = false;
  bool explain_q4_auto = false;
  if (spec_arg == "auto" && !is_q4 && q_arch == "Qwen3_5ForConditionalGeneration" &&
      !dflash.have_model) {
    std::string drafter;
    for (const char* repo : {cli::dflash::kPackedDrafter, cli::dflash::kBf16Drafter}) {
      try {
        loader::resolve_snapshot(repo);
        drafter = repo;
        break;
      } catch (const std::runtime_error&) {
      }
    }
    if (!drafter.empty() && pipe.mode == cli::Parallel::Auto && max_num_seqs > cli::dflash::kDflashSlots &&
        max_num_seqs <= 2 * cli::dflash::kDflashSlots) {
      prepare_qwen();
      if (get_hardware().cards >= 2) per_card = (max_num_seqs + 1) / 2;
    }
    const std::string why = cli::auto_keeps_mtp(drafter, per_card, cli::dflash::kDflashSlots);
    auto_dflash = why.empty();
    if (auto_dflash) {
      dflash.model = drafter;
      dflash.have_model = true;
      print_drafter("spec: auto -> dflash", drafter, "Qwen3.8-27B");
    } else {
      std::print(stderr, "spec: auto -> mtp ({})\n", why);
    }
  }
  if (spec_arg == "auto" && is_q4 && !dflash.have_model) {
    // each model's own drafter (cached_drafter looks per model: Flash-Next's is hidden 2560, Qwen4-35B-A3B's 2048).
    // Qwen4-35B-A3B takes its drafter in every mode up to kDflashSlots requests a card, Flash-Next under tp (both: two
    // groups of drafter sessions and row lists, up to 2 kDflashSlots requests) (cli::qwen4exp::auto_keeps_head; more
    // keep the head, as on Qwen3.8, where --spec dflash would refuse to start); --parallel auto
    // on two cards is tp (replica-tp with several requests on four).
    const std::string q4_name = cli::qwen4exp::model_name(path);
    const bool q4_moe = q4_name == "Qwen4-35B-A3B";
    const std::string drafter = flash_next || q4_moe ? cli::qwen4exp::cached_drafter(q4_name) : "";
    cli::Parallel q4_mode = pipe.mode;
    if (pipe.mode == cli::Parallel::Auto && flash_next) {
      q4_mode = cli::Parallel::Tp;   // two cards visible (checked above)
    } else if (pipe.mode == cli::Parallel::Auto && (q4_seqs || q4_moe)) {
      q4_mode = get_hardware().cards >= 2 ? cli::Parallel::Tp : cli::Parallel::One;
    }
    const uint32_t q4_per_card =
        (q4_moe || flash_next) && q4_mode == cli::Parallel::Tp ? (max_num_seqs + 1) / 2 : per_card;
    const uint32_t q4_slots = cli::qwen4exp::dflash_slots(q4_name, q4_mode, cli::dflash::kDflashSlots);
    const std::string why = cli::qwen4exp::auto_keeps_head(drafter, q4_mode, q4_per_card, q4_slots, q4_name);
    auto_dflash = why.empty();
    if (auto_dflash) {
      dflash.model = drafter;
      dflash.have_model = true;
      print_drafter("spec: auto -> dflash", drafter, q4_name);
    } else if (q4_moe) {
      std::print(stderr, "spec: auto -> mtp ({})\n", why);
    } else if (!flash_next) {
      std::print(stderr, "spec: auto -> mtp (the MTP head; no DFlash drafter for {})\n", cli::qwen4exp::model_name(path));
    } else if (pipe.mode == cli::Parallel::Auto && !q4_seqs && !have_q4_layers && drafter.empty()) {
      explain_q4_auto = true;   // the explanation differs when auto picks TP
    } else {
      std::print(stderr, "spec: auto -> mtp ({})\n", why);
    }
  }
  const cli::Spec spec =
      cli::resolve_spec(auto_dflash ? "dflash" : spec_arg, have_spec_max, spec_max, dflash.have_model);
  const bool mtp_on = spec.kind == cli::SpecKind::Mtp;
  g_in_place.spec = spec.kind == cli::SpecKind::Mtp ? "mtp" : spec.kind == cli::SpecKind::DFlash ? "dflash" : "off";
  g_in_place.spec_auto = spec_arg == "auto";
  g_in_place.spec_max = spec.max_k;
  g_in_place.host_experts = common::enum_name(f.host_experts);
  g_in_place.host_experts_why = "it is for Qwen3.8-Flash-Next, whose experts that do not fit the cards sit in host "
                                "memory; this model keeps every weight on the cards";
  dflash.on = spec.kind == cli::SpecKind::DFlash;
  dflash.max_k = dflash.on ? spec.max_k : dflash.max_k;
  dflash.have_max = have_spec_max;
  // prompt lookup is folded into --spec dflash where lookup inside DFlash is built (one card,
  // one slot - the engine below; --parallel tp - serve_tp; --parallel replica, one request a card). the
  // same inside MTP (--spec auto / mtp, one card, one slot; --parallel replica, one request a card).
  uint32_t mtp_k = mtp_on ? spec.max_k : 0;   // the head's drafts per iteration at most
  // --parallel tp's refusals that need no device (cli/pipeline_args.h check_tp) - before the families'
  // dispatch, so another model under --parallel tp is refused by name.
  cli::check_tp(pipe, {false, false});
  // Qwen3.8-Flash-Next's and Qwen4-35B-A3B's --spec dflash: the model's DFlash 2 drafter from the HF cache when
  // --draft-model names none.
  if (is_q4 && dflash.on && !dflash.have_model) {
    const std::string q4_name = cli::qwen4exp::model_name(path);
    if (!cli::qwen4exp::has_drafter(q4_name))
      throw std::runtime_error("--spec dflash: " + q4_name + " has no DFlash drafter; --spec mtp drafts with its head");
    dflash.model = cli::qwen4exp::cached_drafter(q4_name);
    if (dflash.model.empty())
      throw std::runtime_error("--spec dflash on " + q4_name + " needs its DFlash 2 drafter, which is not in the HF "
                               "cache: hf download " + cli::qwen4exp::drafter_repo(q4_name) +
                               (q4_name == "Qwen4-35B-A3B" ? " (our packed int4 export, 0.4 GB)"
                                                           : " (our packed int4 export, 0.5 GB)"));
    dflash.have_model = true;
    print_drafter("spec: dflash", dflash.model, q4_name);
  }
  cli::dflash::check_flags(dflash);
  // --spec dflash serves up to kDflashSlots requests a card (above it MTP is faster); Qwen4-35B-A3B's and Flash-Next's
  // two cards share 2 kDflashSlots under tp too (the engine's two groups of drafter sessions and row lists).
  // Qwen4-35B-A3B's one-card engine (one card, replica) serves up to kMaxSeqsCard with it (cli::qwen4exp::dflash_slots).
  const std::string q4_serve_name = is_q4 ? cli::qwen4exp::model_name(path) : "";
  const bool q4_moe_serve = q4_serve_name == "Qwen4-35B-A3B";
  // the card count only for Qwen4-35B-A3B and Flash-Next: any other model, or a path that does not resolve, reaches
  // its own refusals below before a device opens
  const bool q4_two = (q4_moe_serve || q4_serve_name == "Qwen3.8-Flash-Next") &&
                      (pipe.mode == cli::Parallel::Tp ||
                       (pipe.mode == cli::Parallel::Auto && get_hardware().cards >= 2));
  if (q4_two) per_card = (max_num_seqs + 1) / 2;
  const uint32_t dflash_slots =
      q4_moe_serve ? cli::qwen4exp::dflash_slots("Qwen4-35B-A3B", q4_two ? cli::Parallel::Tp
                                                 : pipe.mode == cli::Parallel::Auto ? cli::Parallel::One
                                                                                    : pipe.mode,
                                                 cli::dflash::kDflashSlots)
                   : cli::dflash::kDflashSlots;
  if (dflash.on && per_card > dflash_slots &&
      !(pipe.mode == cli::Parallel::Auto && !is_q4 && max_num_seqs <= 2 * cli::dflash::kDflashSlots))
    throw std::runtime_error("--max-num-seqs " + std::to_string(max_num_seqs) + " gives a card " +
                             std::to_string(per_card) + " requests at once; --spec dflash serves up to " +
                             std::to_string(dflash_slots) +
                             " a card (more are faster with MTP) - use --spec mtp, or --max-num-seqs " +
                             std::to_string(per_card < max_num_seqs ? 2 * cli::dflash::kDflashSlots
                                                                    : cli::dflash::kDflashSlots));
  // MTP chooses K per iteration from each request's own acceptance, over the int8 head's measured
  // cost table (the Qwen family) or Qwen3.8-Flash-Next's own (its verify rows read their own experts).
  if (mtp_on && spec.adaptive) {
    options.mtp_auto = true;
    options.mtp_adaptive.max_k = spec.max_k;
    options.mtp_adaptive.cost = is_q4 ? server::MtpCost::flash_next() : server::MtpCost::int8_head();
    // tensor parallel's own table (its verify rows cross at M rows, its drafts read half the head);
    // Qwen3.8-Flash-Next's under tp.
    if (pipe.tp() || pipe.pairs())
      options.mtp_adaptive.cost = is_q4 ? server::MtpCost::tp_flash_next() : server::MtpCost::tp_int8_head();
  }
  // the drafter's AdaptiveK policy (the server's adaptive loop, over the drafter's cost table).
  if (dflash.on) {
    cli::dflash::resolve_format(dflash);
    options.mtp_auto = true;
    options.mtp_adaptive.max_k = dflash.max_k;
    options.mtp_adaptive.cost = is_q4 ? server::MtpCost::flash_next_dflash() : cli::dflash::cost(dflash, lm_head);
  }

  // Qwen3.8-Flash-Next (model_type qwen4_exp) runs runtime::qwen4exp::Qwen4ExpTpEngine (two cards only), the Qwen4
  // family runtime::qwen4exp::Qwen4ExpEngine (one card) too,
  // behind PipelineEngineAdapterT - dispatched here, before the Qwen family's kv-cache and parallel rules
  // (its own, cli::qwen4exp::check_serve, replace them), as b70-decode dispatches it.
  if (is_q4) {
    cli::qwen4exp::ServeArgs qs;
    qs.snapshot_dir = loader::resolve_snapshot(path);
    options.sampling_defaults = generation_defaults(qs.snapshot_dir, f);
    cli::qwen4exp::DecodeArgs& qa = qs.args;
    qa.path = qs.snapshot_dir;
    qa.max_len = max_len_arg;
    qa.reserve = mem_reserve;
    qa.lm_head = lm_head;   // int8, as every served model
    qa.layers = q4_layers;
    qa.layers_auto = q4_layers_auto;
    qa.pipe = pipe;
    qa.parallel_given = parallel_given || q4_seqs;
    qa.seqs = max_num_seqs;
    qa.prefill = true;      // every request prefills: the plan carries the prefill scratch
    qa.host_experts = host_experts;
    qa.host_experts_given = host_experts != runtime::qwen4exp::CpuExperts::Mode::Adaptive;
    qa.ple_table = ple_table;
    qa.weights_cache = f.weights_cache;
    qa.pp_backend_given = have_pp_backend;
    qa.pp_backend = pp_backend;
    qa.pp_chunk = pp_asked;
    qa.kv8 = kv_cache == runtime::KvCache::Int8;
    qs.mtp_k = mtp_k;       // the deepest K; the server picks each iteration's (options.mtp_adaptive)
    qs.dflash = dflash;     // --spec dflash: the drafter in place of the head
    qa.load_mtp = qs.loads_head();
    qs.prefix_auto = prefix_auto;
    qs.prefix_cache_gb = prefix_cache_gb;
    qa.prefix_bytes = prefix_auto ? 0 : size_t(prefix_cache_gb) << 30;   // settle counts an explicit cache
    // --vision: the tower's VRAM kept off device 0 before the KV and the experts are sized
    qs.vision_dir = vision_dir;
    qs.vision_max_pixels = f.vision_max_pixels.value;
    qs.vision_min_pixels = f.vision_min_pixels.value;
    if (!qs.vision_dir.empty())
      qa.vision_bytes = cli::VisionSide::planned_bytes(qs.vision_dir, qs.vision_max_pixels, qs.vision_min_pixels);
    return serve_qwen4exp(qs, options, hardware, q4_files, explain_q4_auto);
  }
  // --vision on Qwen3.8: the tower's VRAM kept off card 0 by every plan below, then loaded beside the engine
  QwenVision qwen_vision{vision_dir, f.vision_max_pixels.value, f.vision_min_pixels.value, 0};
  if (!vision_dir.empty()) {
    qwen_vision.bytes = cli::VisionSide::planned_bytes(vision_dir, qwen_vision.max_pixels, qwen_vision.min_pixels);
    std::print(stderr, "vision: card 0 keeps {:.3f} GB for the tower beside the context; --vision off gives it back to "
               "the context, --vision-max-pixels N shrinks the tower's scratch\n", qwen_vision.bytes / 1e9);
  }
  runtime::PrefillPath pp_path = cli::prefill_path(
      true, have_pp_backend ? pp_backend : runtime::prefill::default_prefill_backend());
  cli::check_int8_prefill_kv8(pp_path.backend, kv_cache, int8_dense);

  // The chat format (template variables, reasoning tags, tool-call syntax) follows config.json's model_type.
  options.chat_format = server::ChatFormat::for_model_type(model_type);
  prepare_qwen();
  auto& [snapshot_dir, eos, trained, desc, tokenizer, chat_template] = *qwen_files;
  options.sampling_defaults = generation_defaults(snapshot_dir, f);
  if (dflash.on) cli::dflash::resolve_format(dflash, &desc);
  const cli::Hardware& hw = get_hardware();
  if (pipe.tp()) cli::require_not_four_for_tp(hw.cards);   // as given: auto picks its own pair
  if (pipe.mode == cli::Parallel::Auto && max_num_seqs > 1 && !q4_seqs)
    std::print(stderr, "parallel: auto -> {} (--max-num-seqs {:d})\n",
               hw.cards >= 2 ? "replica (two cards: each card its slots)" : "1 (one card: its slots)", max_num_seqs);
  if (!q4_seqs) cli::resolve_max_num_seqs(pipe, max_num_seqs, hw.cards);
  if (pipe.replica()) cli::require_two_devices_for_replica(hw.cards);   // one engine per card

  // --parallel auto on two B70s serves Qwen3.8 under tensor parallel (cli::tp_auto,
  // on since the twin count, cli::kTpAuto) - one request at a time, faster; --max-num-seqs above 1 chose replica
  // (or one card's slots) above, cli::resolve_max_num_seqs.
  std::string tp_why;
  if (pipe.mode == cli::Parallel::Auto &&
      cli::tp_auto(snapshot_dir, max_len_arg, hw.cards,
                   have_pp_backend && pp_backend != runtime::PrefillBackend::L0)) {
    pipe.mode = cli::Parallel::Tp;
    tp_why = " (auto: two cards with peer access, Qwen3.8)";
    std::print(stderr, "parallel: auto -> tp (two cards with peer access, Qwen3.8: every layer split over both)\n");
    if (mtp_on && spec.adaptive) options.mtp_adaptive.cost = server::MtpCost::tp_int8_head();
  }
  // --parallel auto with an asked context: one card when the model and the context fit it, else tensor parallel
  // (cli::fits_one_card, from the checkpoint's descriptor before the load).
  if (pipe.mode == cli::Parallel::Auto &&
      !cli::fits_one_card(snapshot_dir, max_len_arg, mtp_on, kv_cache, pp_path, hw.card_bytes, mem_reserve,
                          qwen_vision.bytes)) {
    if (hw.cards < 2)
      throw std::runtime_error("--parallel auto: this model at this --max-len does not fit one card and Level Zero "
                               "shows one - a shorter --max-len, or both cards visible (ZE_AFFINITY_MASK=0,1)");
    pipe.mode = cli::Parallel::Tp;
    tp_why = " (auto: the model and the context do not fit one card)";
    std::print(stderr, "parallel: auto -> tp (the model and the context do not fit one card)\n");
    if (mtp_on && spec.adaptive) options.mtp_adaptive.cost = server::MtpCost::tp_int8_head();
  }
  if (pipe.pairs()) cli::require_four_devices_for_pairs(hw.cards);   // two pairs of cards, serve_tp_pairs' flow
  if (pipe.tp() || pipe.mode == cli::Parallel::ReplicaTp) {   // tensor parallel, serve_tp's own flow
    if (dflash.on) options.mtp_adaptive.cost = cli::dflash::cost(dflash, lm_head, true);   // TP's own table
    TpServe ts;
    ts.vision = qwen_vision;
    ts.backend = pp_path.backend;
    ts.pp_asked = pp_asked;
    ts.auto_why = tp_why;
    ts.snapshot_dir = snapshot_dir;
    ts.max_len_arg = max_len_arg;
    ts.trained = trained;
    ts.mem_reserve = mem_reserve;
    ts.kv_cache = kv_cache;
    ts.lm_head = lm_head;
    ts.mtp_k = mtp_k;
    ts.mtp_auto = mtp_on && spec.adaptive;
    ts.prefix_auto = prefix_auto;
    ts.prefix_cache_gb = prefix_cache_gb;
    ts.eos = eos;
    ts.dflash = dflash;
    ts.dflash_lookup = spec.kind == cli::SpecKind::DFlash;
    ts.max_num_seqs = max_num_seqs;
    // Qwen3.8-27B under tp always takes one kernel form at every row count (the cards' sums cross in bf16 at every
    // step), so a request's output is the same whatever else runs beside it and with the proposer on or off: x0.984
    // decode on 36 tool-call requests, kept for the guarantee
    ts.deterministic = true;
    if (pipe.pairs()) return serve_tp_pairs(ts, hw.pairs, options, tokenizer, chat_template);
    return serve_tp(ts, options, tokenizer, chat_template);
  }
  if (pipe.replica()) {   // one engine per card behind the scheduler
    ReplicaServe rs;
    rs.vision = qwen_vision;
    rs.snapshot_dir = snapshot_dir;
    rs.max_len_arg = max_len_arg;
    rs.trained = trained;
    rs.mem_reserve = mem_reserve;
    rs.kv_cache = kv_cache;
    rs.lm_head = lm_head;
    rs.mtp_k = mtp_k;
    rs.mtp_auto = mtp_on && spec.adaptive;
    rs.have_pp_backend = have_pp_backend;
    rs.pp_backend = pp_backend;
    rs.pp_path = pp_path;
    rs.pp_asked = pp_asked;
    rs.prefix_auto = prefix_auto;
    rs.prefix_cache_gb = prefix_cache_gb;
    rs.eos = eos;
    rs.max_num_seqs = max_num_seqs;
    rs.dflash = dflash;
    rs.mtp_lookup = mtp_on;   // the cards' one-slot engines; serve_replica checks
    rs.dflash_lookup = spec.kind == cli::SpecKind::DFlash;   // --spec dflash folds lookup in on each card, as on one card
    return serve_replica(rs, options, tokenizer, chat_template);
  }
  std::unique_ptr<l0::Context> d0 = std::make_unique<l0::Context>(cli::active_pair[0]);
  l0::Context& context = *d0;
  loader::LoadedModel model = [&] {
    StdoutToStderr redirect;
    return loader::load(context, snapshot_dir, cli::load_len(max_len_arg, trained),
                        /*mtp=*/mtp_k > 0, lm_head);
  }();
  model.mrope = cli::mrope_builds(vision_dir);   // --vision: the M-RoPE writers
  cli::dflash::main_candidate_head(context, model, mtp_k > 0);   // before the plan
  // the drafter beside the target, before the plan (its weights and buffers, and the engine's verify
  // slots and prefill taps for it, come out of what auto can give the context).
  std::unique_ptr<cli::dflash::Loaded> drafter_load;
  if (dflash.on) drafter_load = std::make_unique<cli::dflash::Loaded>(cli::dflash::load(context, dflash, model));
  // the prefill chunk cap - 2048, or 4096 when the plan has room (cli/settle_chunk_cap) -
  // planned with max_len and given to the engine; auto plans at 4096 (cli::planned_chunk_cap).
  const uint32_t asked_cap = pp_asked ? runtime::prefill_chunk_cap_for(pp_asked, *model.desc) : 0;
  pp_path.chunk_cap = cli::planned_chunk_cap(asked_cap, *model.desc, max_len_arg);
  const runtime::DrafterPlan drafter_plan = drafter_load ? drafter_load->plan : runtime::DrafterPlan{};
  // the tower also sits on this card: the plans keep its bytes beside the reserve (qwen_vision.bytes)
  // --max-num-seqs (slots): N > 1 sequences on this card, several requests at once (not beside a draft
  // vocabulary: refused above). 1: settle()'s one slot.
  // the N requests share a KV page pool (settle_pool: what N sequences' state leaves, in pages; a
  // request up to the trained context or --max-len) - with the MTP head, none, or a DFlash drafter, whose
  // sessions are a fixed size whatever a request's length.
  std::vector<uint32_t> slot_lens;
  uint32_t max_len = 0;
  runtime::PoolShape pool;
  if (max_num_seqs > 1) {
    pool = cli::settle_pool(context, model, max_len_arg, max_num_seqs, mem_reserve, pp_path, kv_cache, drafter_plan,
                            qwen_vision.bytes);
    max_len = uint32_t(pool.positions());
    slot_lens.assign(max_num_seqs, pool.cap);
  } else {
    max_len = cli::settle(context, model, max_len_arg, mem_reserve, pp_path, kv_cache, drafter_plan, qwen_vision.bytes);
    slot_lens = {max_len};
  }
  size_t spare = 0;   // what the plan leaves free: the prompt pass's resident slabs
  const runtime::PrefillPath settled =
      cli::settle_chunk_cap(context, model, max_len, mem_reserve, pp_path, kv_cache, drafter_plan, asked_cap, 0, 1,
                            pool.pages != 0 ? &pool : nullptr, &spare, qwen_vision.bytes);
  const std::string layout = pool.pages != 0 ? std::to_string(pool.seqs) + " sharing " + std::to_string(pool.pages) +
                                                   " KV pages, one up to " + std::to_string(pool.cap)
                                             : std::to_string(max_len);
  std::print(stderr, "slots: {:d} ({}) - {}\n", slot_lens.size(), layout.c_str(),
             slot_lens.size() > 1 ? "several requests at once on this card" : "one request at a time");
  std::unique_ptr<runtime::dflash::DFlashDrafter> drafter;
  if (drafter_load)
    drafter = std::make_unique<runtime::dflash::DFlashDrafter>(context, std::move(drafter_load->w),
                                                               drafter_load->head_rows, max_len, dflash.max_k,
                                                               uint32_t(slot_lens.size()));
  runtime::Engine engine(context, std::move(model), max_len, /*debug_resid=*/false, kv_cache, drafter.get(),
                         slot_lens.size() > 1 ? slot_lens : std::vector<uint32_t>{}, pool.pages);
  if (drafter) drafter->attach(engine);
  if (have_pp_backend) engine.set_prefill_backend(pp_backend);
  engine.set_prefill_chunk_cap(settled.chunk_cap);
  engine.set_prefill_resident_budget(spare);
  // Prefill setup at load, not in the first request: on l0-int8 this is the
  // one-time rotated column-scale pass.
  engine.prepare_prefill();
  std::print(stderr, "{}\n", engine.memory_line().c_str());
  const VisionHeld vision_held = attach_vision(options, context, snapshot_dir, qwen_vision);
  // the sampler masks at the tokenizer's count, the greedy argmax at the
  // descriptor's vocab_used (argmax.cl VOCAB_USED). They agree on every model served:
  // Qwen3.8 248077. A checkpoint whose
  // tokenizer.json and descriptor disagree is said once at startup
  // rather than discovered as an undecodable id.
  const model::ModelDesc& served = *engine.model().desc;
  if (tokenizer.vocab_used() != served.vocab_used)
    std::print(stderr,
               "note: tokenizer.json defines {:d} ids, {}'s greedy argmax masks from {:d}; sampling "
               "masks from {:d}\n",
               tokenizer.vocab_used(), served.name.c_str(), served.vocab_used,
               tokenizer.vocab_used());
  const bool lookup_inside = spec.kind == cli::SpecKind::DFlash && engine.slots() == 1;   // folded into dflash
  options.spec_dflash_lookup = lookup_inside;
  options.spec_mtp_lookup = mtp_on;   // (beside slots too)
  // a drafter's block of 16 verifies K 8..15 where the engine built its 16-row list (one slot, bf16 KV, the int8
  // head); elsewhere its K stops at 7
  if (dflash.on) options.mtp_adaptive.max_k = dflash.max_k = std::min(dflash.max_k, engine.max_draft());
  EngineAdapter engine_adapter(engine, tokenizer.vocab_used(), dflash.on ? dflash.max_k : mtp_k, /*lookup=*/false,
                               dflash.on, lookup_inside);
  q38_stop(engine_adapter, cli::dflash::draft_stop(dflash), options);
  options.eos_ids = eos;
  // Sized after the model is loaded, so "available" already excludes the process's own load.
  const std::unique_ptr<PinnedAlloc> prefix_alloc =
      make_prefix_alloc(context, prefix_auto, prefix_cache_gb, options, /*two_cards=*/false);
  options.parallel_desc = "1 card";
  // several slots - the scheduler over cli::SlotsEngine (the serial server's EngineAdapter per slot, the
  // row lists for a step of several requests).
  std::unique_ptr<cli::SlotsEngine> slots_engine;
  if (engine.slots() > 1) {
    slots_engine = std::make_unique<cli::SlotsEngine>(engine, tokenizer.vocab_used(), dflash.on ? dflash.max_k : mtp_k,
                                                      /*lookup=*/false, /*hooked=*/options.prefix_cache_bytes != 0,
                                                      runtime::Engine::kMaxRows, dflash.on);
    q38_cut(*slots_engine, cli::dflash::draft_stop(dflash), options);
    options.parallel_desc = "1 card, " + std::to_string(engine.slots()) + " sequence slots (" + layout + ")";
  }
  std::optional<server::LiveCost> live;   // the round costs: the table, not timed
  if (mtp_on || dflash.on) {
    const server::RowCost rp{dflash.on};
    if (slots_engine) {
      fixed_round_costs(live, slots_engine->adapter(0), options, options.mtp_adaptive.cost, rp);
      slots_engine->set_live_costs(&*live);
    } else {
      fixed_round_costs(live, engine_adapter, options, options.mtp_adaptive.cost, rp);
    }
  }
  if (slots_engine) {
    cli::InPlace in = g_in_place;
    in.set_proposer = [&slots_engine](uint32_t k, bool on) { slots_engine->set_spec(on ? k : 0); };
    options.reconfigure = cli::reconfigure<Flags>(std::move(in), options);
  } else {
    reconfigure_in_place(options, engine_adapter, dflash.on, lookup_inside);
  }
  server::Server server({tokenizer, chat_template, slots_engine ? slots_engine->adapter(0) : engine_adapter}, options,
                        slots_engine.get());

  std::print(stderr, "b70-serve: {} on http://{}:{:d}, max_len {:d}, eos ", options.served_model.c_str(),
             options.host.c_str(), options.port, max_len);
  print_eos(eos);
  std::print(stderr, ", prefill backend {}, mtp {}{:d}, lm_head {}, kv cache {}\n",
             runtime::prefill_backend_name(engine.prefill_backend()), mtp_on && spec.adaptive ? "auto, max " : "",
             mtp_k, loader::lm_head_form_name(lm_head),
             runtime::kv_cache_name(engine.kv_cache()));
  print_proposer(options, mtp_on && spec.adaptive);
  cli::notice_int8_prefill(engine.prefill_backend(), served);
  if (options.spec_mtp_lookup)
    std::print(stderr,
               "spec mtp: prompt lookup inside MTP - ENTER a match of >= {:d} ids, STAY while a verify keeps >= {:d} (and "
               "a match of >= {:d} remains), K {:d} lookup drafts\n",
               server::LookupInDFlash::kEnterMatch, server::LookupInDFlash::kStayAccepted,
               server::LookupInDFlash::kStayMatch, mtp_k);
  if (options.spec_mtp_lookup && engine.wide_built()) {   // the 32-row list where it is built
    const uint32_t wk = engine.widest_k();
    std::print(stderr,
               "spec mtp: long lookup runs - up to {:d} drafts in one {:d}-row verify while a run keeps them{}; a match "
               "of >= {:d} ids enters when the head's first two drafts agree with it; the 32- and 64-row lists captured in {:.0f} ms\n",
               wk, wk + 1,
               wk == runtime::Engine::kDeepK64
                   ? std::format(" (64 rows up to {:d} keys, 32 rows beyond)", runtime::kDeep64MaxKeys)
                   : std::string(),
               server::LookupInDFlash::kConfirmMatch, engine.deep_capture_ms()[0] + engine.deep_capture_ms()[1]);
  }
  if (drafter) {   // the drafter's policy line (print_proposer's format)
    std::print(stderr, "spec dflash: {} drafter, K <= {:d}, ", loader::draft_format_name(dflash.format), dflash.max_k);
    print_cost_table(options.mtp_adaptive.cost);
    if (lookup_inside)
      std::print(stderr,
                 "spec dflash: prompt lookup inside DFlash - ENTER a match of >= {:d} ids beyond the drafter's "
                 "window {:d}, STAY while a verify keeps >= {:d} (and a match of >= {:d} remains), K {:d} lookup drafts\n",
                 server::LookupInDFlash::kEnterMatch, drafter->window(), server::LookupInDFlash::kStayAccepted,
                 server::LookupInDFlash::kStayMatch, dflash.max_k);
    else if (spec.kind == cli::SpecKind::DFlash)
      std::print(stderr, "spec dflash: prompt lookup inside DFlash off (several sequence slots)\n");
  }

  return listen_until_stopped(server, options);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::print(stderr, "b70-serve: {}\n", error.what());
    return 1;
  }
}
