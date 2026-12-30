#pragma once
// b70-serve's flags (cli/flags.h: each member is its flag, its default and its --help text).
#include <cstdint>
#include <string>

#include "cli/flags.h"
#include "cli/n_gram_location.h"
#include "cli/pipeline_args.h"   // cli::Parallel
#include "mqb/prefill/prefill_backend.h"

namespace cli::serve {

using cli::flags::Arg;
using cli::flags::Help;
using cli::flags::Section;
struct Flags {
  [[=Help("S", "speculative decoding: auto, off, mtp (the model's own head), dflash (a drafter with a\n"
               "checkpoint of its own). auto: that drafter where its checkpoint is in the HF cache, else\n"
               "the model's own head, else none (the table below). The startup log says which, and whether\n"
               "a request's earlier text is copied as drafts too (prompt lookup). Greedy output unchanged.")]]
  std::string spec = "auto";
  [[=Help("K", "the most drafts a step, up to what the drafter takes; more is refused, naming the\n"
               "drafter's most.", "the most")]]
  Arg<uint32_t> spec_max;   // its range is the proposer's: checked below
  [[=Help("P", "the drafter's checkpoint: a directory or HF repo id, a packed int4 export or a bf16\n"
               "release (loaded as int8). Without it --spec auto and dflash take the first of the model's\n"
               "checkpoints (the table below) in the HF cache; dflash is refused where none is there.")]]
  Arg<std::string> draft_model;
  [[=Help("N", "how many requests run at once (vLLM's flag); the context follows. 1:\n"
               "one request at the largest context that fits. N > 1: the requests share the KV\n"
               "cache pages of their model copy, and any one may grow to all of them (up to the\n"
               "trained context or --max-len). The most: 8 on one card, 16 on tp and on replica,\n"
               "32 on replica-tp.")]]
  Arg<uint32_t> max_num_seqs{1};   // (cli/pipeline_args.h)
  [[=Help("auto|L", "auto: the largest context that fits beside the weights (with\n"
                    "--max-num-seqs, the most one request may use), at most the trained one; L: exactly\n"
                    "L, any multiple of 256 up to the trained context, refused if it does not fit.")]]
  std::string max_len = "auto";
  [[=Help("P", "auto: two cards (tp) wherever two usable ones are there and the model runs on two, with\n"
               "one request as with several; on four cards two pairs (replica-tp) from the number of\n"
               "requests the table below names, else tp on one pair. 1: one card.\n"
               "tp: every layer split over two cards (needs peer access), the fastest single request.\n"
               "replica: a copy of the model on each of two cards, one drafter each; --max-num-seqs 2 to\n"
               "16 (2 when not given: one request a card).\n"
               "replica-tp (four cards): two pairs of cards behind one server, each pair tp.\n"
               "A mode that needs a number of cards the model does not run on is refused (the table).")]]
  cli::Parallel parallel = cli::Parallel::Auto;
  [[=Help("", "a request's output the same as a cold run's on every hit of the prefix cache: a follow-up turn over\n"
              "an earlier answer restores the prompt pass's snapshot before it and computes the answer's ids again,\n"
              "instead of resuming from the state decode wrote. Costs the answer's ids in the next turn's prompt\n"
              "pass. A model's prompt pass may also keep one form for a short turn deep in the cache, so that a\n"
              "hit restores a little before the prompt's end.")]]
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
  [[=Help("KEY", "every request must send this key (Authorization: Bearer KEY; /v1/messages also x-api-key: KEY),\n"
                 "or gets 401, a request without a key too. /health, /ready and /metrics are never checked.\n"
                 "Without the flag, B70_API_KEY from the environment (out of the process list).")]]
  Arg<std::string> api_key;
  [[=Help("FILE", "named API keys, one a line: <name> <sha256 hex of the key> [max_concurrent=N]\n"
                  "[tokens_per_minute=N]; read again when the file changes. Every request must send one of them,\n"
                  "/metrics too; a key past its limit gets 429. The name goes on the request log, the metrics'\n"
                  "key label and the trace. Not with --api-key. Without the flag, B70_API_KEYS_FILE.")]]
  Arg<std::string> api_keys;
  [[=Help("", "chat requests: prefill to len - 1 and run the last id as one decode\n"
              "step, so a thinking model's next turn is a prefix cache hit right there (agentic sessions;\n"
              "off for benchmarks and the golden gates).")]]
  bool prefix_split_last = false;
  [[=Help("N", "chat requests: the most tokens of reasoning before the server writes its close and the model\n"
               "answers (a request's reasoning_budget_tokens, thinking_budget_tokens or\n"
               "thinking_token_budget wins). -1: no cap, 0: no reasoning at all.")]]
  std::string reasoning_budget = "-1";
  [[=Help("JSON", "vLLM's flag: sampling defaults over the model's generation_config.json, e.g.\n"
                  "'{\"temperature\": 0.6, \"top_p\": 0.95, \"top_k\": 20, \"presence_penalty\": 1.5}' (also\n"
                  "min_p, repetition_penalty, frequency_penalty). A request's own fields win. A top_k above\n"
                  "64 reads each token's whole vocabulary row back: slower decode. Between the file\n"
                  "and the flag a built-in loop default: the model's presence_penalty (the table below), for\n"
                  "sampled requests; the flag's presence_penalty replaces it (0: off). The server's presence\n"
                  "and frequency penalties skip the ids inside a tool call; a request's own apply everywhere.\n"
                  "Greedy requests never get the default.")]]
  std::string override_generation_config;
  [[=Help("auto|gpu|cpu", "where a model keeps experts in host memory, how they are served: auto picks per step from a\n"
              "startup measurement (default), gpu reads them over PCIe into the card, cpu\n"
              "computes them on the CPU.")]]
  Arg<std::string> host_experts{"auto"};
  [[=Help("GB", "Mistral 5: cap the embedding and experts in pinned host memory, in decimal GB (0: no cap).")]]
  Arg<std::string> ram_gb{"0"};
  [[=Help("off|on|P", "image input: the model's vision tower, on the card with the most memory left\n"
                      "(its memory is taken from the context). off: image parts are refused. on: the checkpoint's\n"
                      "own tower; P: another checkpoint's tower and image processor, a directory\n"
                      "or HF repo id (the model's release).")]]
  std::string vision = "off";   // (mqb/media_tower/start.h)
  [[=Help("N", "the largest image, pixels: a larger one is scaled down to it as the image processor\n"
               "does, or refused by a processor that never rescales. The tower's scratch grows with it.")]]
  Arg<uint32_t> vision_max_pixels{4194304};
  [[=Help("N", "the smallest image, pixels: a smaller one is scaled up to it as the image processor\n"
               "does (default: the checkpoint's own; vLLM's mm-processor-kwargs min_pixels). A larger\n"
               "value gives a small picture more tokens. At most --vision-max-pixels; refused where the\n"
               "model's processor never rescales.")]]
  Arg<uint32_t> vision_min_pixels;
  [[=Help("JSON", "vLLM's flag: the most images one request may hold, '{\"image\": N}' (images are the only\n"
                  "kind taken); a request of more is refused before any of them is read. 64: about what an\n"
                  "agent's screenshots of a long session come to; 64 fresh images at the decoder's worst\n"
                  "(a 100 MP progressive JPEG, ~6.5 s each) are ~7 minutes of decode for that request.")]]
  Arg<std::string> limit_mm_per_prompt{R"({"image": 64})"};
  [[=Help("", "where a model's n-gram table is kept (the table below names the models): ssd reads its\n"
              "rows from the model's ple-int8/ folder on its drive as each step needs them (wants a\n"
              "fast NVMe), ram pins it in host memory (the same output), auto: ram on more than one\n"
              "card where host memory holds it and leaves the prefix cache its room, else ssd; the\n"
              "start says which.")]]
  Arg<cli::NGramLocation> n_gram_location{cli::NGramLocation::Auto};
  [[=Help("DIR", "keep the repacked weights in DIR, about the checkpoint's own size. The first load writes\n"
                 "them; a later load of the same checkpoint and layout reads them instead of repacking.\n"
                 "Off without it; a model that answers no chat route loads without it.")]]
  std::string weights_cache;
  [[=Help("on|PATH", "the vision encoder in a process of its own (b70-visiond): on starts it beside\n"
                "this binary on a socket of this server's own and greets it; PATH connects to a daemon\n"
                "already listening there. The startup line names the card the daemon holds and the\n"
                "encoder behind it. With --vision on, image requests encode through it: the daemon\n"
                "loads the tower and its weights (the plan keeps their bytes free on the card the tower\n"
                "would take, wherever the daemon sits), and this process loads no vision weights - text serving\n"
                "does not notice a daemon that is not there.")]]
  std::string vision_sidecar;
  [[=Help("N", "--vision-sidecar on: the card the daemon seats itself on, counted over every card of the\n"
               "machine (ZE_AFFINITY_MASK does not reach the daemon then). Without it the daemon takes\n"
               "the card with the most memory left, where the memory plan leaves room for the tower. Name a card\n"
               "this server does not use.")]]
  Arg<uint32_t> vision_device;
  [[=Section("\n  Number formats:\n"),
    =Help("bf16|int8", "the KV cache's form; int8 halves it.", "bf16")]]
  std::string kv_cache;   // empty: mqb::mnemosyne::default_kv_cache()
  [[=Help("",
          "the prompt pass: bf16, or int8, which is faster and less exact. How much faster is the\n"
          "model's own (the table below); what it changes on the model served is printed at the\n"
          "start. A model whose int8 pass needs it also gets --kv-cache int8.",
          "l0")]] Arg<mqb::prefill::PrefillBackend> prefill_backend;
  [[=Section("\n  Developer:\n"),
    =Help("auto|4k|8k|16k|N", "The prompt pass's chunk width. auto is the planner's pick for the model, context and\n"
                              "prompt pass; a width (4k, 8k, 16k, or rows) plans that scratch and is refused at startup\n"
                              "when the model's prompt-pass binaries are not built that wide or the plan does not fit.\n"
                              "A wider chunk reads each weight slab fewer times and takes the VRAM of the expert cache\n"
                              "or the context.",
                  "auto")]]
  Arg<std::string> prefill_chunk;
};

}  // namespace cli::serve
