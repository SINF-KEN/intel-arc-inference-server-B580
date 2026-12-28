#pragma once
// b70-serve --metrics: GET /metrics in the Prometheus text format (version 0.0.4), under vLLM's metric names, labels
// and histogram buckets (vllm/v1/metrics/loggers.py, buckets.py, spec_decode/metrics.py), so vLLM's Grafana dashboard
// and scrapers read it unchanged; b70:* only for what vLLM has no name for. Recording is relaxed atomics: a decode
// step or the scheduler's tick never waits for a scrape. Tested by tests/server/metrics_test.cc.
#include <atomic>
#include <meta>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace server {

// Where to get vLLM's dashboard (its Prometheus config, prometheus.yaml, is in the same folder).
inline constexpr const char* kVllmDashboard =
    "https://github.com/vllm-project/vllm/blob/main/examples/observability/prometheus_grafana/grafana.json";

// The text format's pieces. `labels` is a rendered list (`a="x",b="y"`, possibly empty).
std::string escape_label(std::string_view value);   // \ " and newline escaped
std::string label(std::string_view key, std::string_view value);   // key="value", the value escaped
std::string number(double v);   // Python's float repr, as prometheus_client writes it: 1.0, 0.25, +Inf
void write_head(std::string& out, std::string_view name, std::string_view help, std::string_view type);
void write_sample(std::string& out, std::string_view name, std::string_view labels, double value);
// The mode: the lead of `parallel` (Options::parallel_desc): "1 card", "tp", "replica", ...
std::string mode_of(std::string_view parallel);
// b70:info: the mode (mode_of) and the engine's version.
void write_info(std::string& out, std::string_view labels, std::string_view parallel);

// A series' exposed name and its HELP text, on a member of Metrics::Series: Metrics::text writes the members in
// their order, each under its HELP and TYPE lines (the TYPE is the member type's kType) by the type's `write`.
struct Metric {
  const char* name;
  const char* help;
  consteval Metric(std::string_view n, std::string_view h)
      : name(std::define_static_string(n)), help(std::define_static_string(h)) {}
};

// A counter of whole numbers.
struct Counter {
  static constexpr const char* kType = "counter";
  std::atomic<uint64_t> n{0};
  void add(uint64_t v) { n.fetch_add(v, std::memory_order_relaxed); }
  uint64_t get() const { return n.load(std::memory_order_relaxed); }
  void write(std::string& out, std::string_view name, std::string_view labels) const;
};

// A finished request's reasons, as vLLM's finished_reason label names them.
inline constexpr const char* kFinishedReasons[] = {"stop", "length", "abort", "error", "repetition"};

// A counter per finished reason, labelled finished_reason.
struct ReasonCounters {
  static constexpr const char* kType = "counter";
  Counter by[std::size(kFinishedReasons)];
  void add(std::string_view reason);   // an unknown reason counts as an error
  void write(std::string& out, std::string_view name, std::string_view labels) const;
};

// A counter per draft position up to `kPositions`, labelled position; written up to the most drafts one iteration
// verified.
struct PositionCounters {
  static constexpr const char* kType = "counter";
  static constexpr uint32_t kPositions = 64;
  Counter at[kPositions];
  std::atomic<uint32_t> positions{0};
  void add(uint32_t drafted, uint32_t accepted);
  void write(std::string& out, std::string_view name, std::string_view labels) const;
};

// A histogram over fixed upper bounds; written cumulative with +Inf, _sum and _count.
class Histogram {
 public:
  static constexpr const char* kType = "histogram";
  explicit Histogram(std::vector<double> bounds);
  void observe(double v);
  void write(std::string& out, std::string_view name, std::string_view labels) const;
  double sum() const { return sum_.load(std::memory_order_relaxed); }

 private:
  std::vector<double> bounds_;
  std::unique_ptr<std::atomic<uint64_t>[]> counts_;   // per bound, then the +Inf bucket (not cumulative)
  std::atomic<double> sum_{0};
};

// vLLM's bucket families.
std::vector<double> request_latency_buckets();
std::vector<double> time_to_first_token_buckets();
std::vector<double> inter_token_latency_buckets();
std::vector<double> request_tokens_buckets(uint32_t max_model_len);   // 1, 2, 5, 10, ... up to max_model_len

// The chat server's metrics (server::Server with Options::metrics), every series labelled model_name (the name
// /v1/models lists) and engine="0". `keyed` (--api-keys' named keys): the request, token, latency and speculative
// series once a key, labelled key="<name>" - only the file's names, as the requests' keys bring them.
class Metrics {
 public:
  // `parallel`: Options::parallel_desc.
  Metrics(std::string model_name, uint32_t max_model_len, std::string parallel, bool keyed = false);

  // What the scheduler state reads at a scrape.
  struct State {
    double running = 0, waiting = 0;
    double kv_usage = 0;   // 0..1
  };

  // One finished request (the times are steady seconds). `reason`: stop, length, abort, error or repetition.
  struct Request {
    const char* reason = "stop";
    uint32_t prompt_tokens = 0, cached_tokens = 0, generation_tokens = 0;
    std::optional<uint32_t> max_tokens;   // the request's max_tokens as sent
    double arrived = 0, scheduled = 0;    // the HTTP handler took it; it left the queue
    double first_token = 0;               // 0: none came
    double finished = 0;
    bool prefix_cache = false;   // the prefix cache was on: its query and hit counters move only then, as vLLM's
    std::string key;             // its API key's name (read only when keyed)
  };
  void finished(const Request& r);
  // A request that failed before it had an outcome (an engine error, a cancel before its prefill): its reason alone.
  void failed(const char* reason, const std::string& key = "");
  // A speculative iteration: the drafts verified and the ones kept.
  void spec_step(uint32_t drafted, uint32_t kept, const std::string& key = "");
  void inter_token(double seconds, const std::string& key = "");

  // `trace_spans_dropped`: --otlp-traces-endpoint's spans the full export queue dropped (b70:trace_spans_dropped_total).
  std::string text(const State& s, std::optional<uint64_t> trace_spans_dropped = std::nullopt) const;

  static constexpr uint32_t kSpecPositions = PositionCounters::kPositions;   // per-position acceptance counted up to here

 private:
  // The recorded series in the order /metrics writes them (after the scheduler state's gauges).
  struct Series {
    explicit Series(uint32_t max_model_len);
    [[=Metric("vllm:prefix_cache_queries_total", "Prefix cache queries, in terms of number of queried tokens.")]]
    Counter prefix_queries;
    [[=Metric("vllm:prefix_cache_hits_total", "Prefix cache hits, in terms of number of cached tokens.")]]
    Counter prefix_hits;
    [[=Metric("vllm:prompt_tokens_total", "Number of prefill tokens processed.")]] Counter prompt_tokens;
    [[=Metric("vllm:generation_tokens_total", "Number of generation tokens processed.")]] Counter generation_tokens;
    [[=Metric("vllm:request_success_total", "Count of successfully processed requests.")]] ReasonCounters success;
    [[=Metric("vllm:request_prompt_tokens", "Number of prefill tokens processed.")]] Histogram prompt_len;
    [[=Metric("vllm:request_generation_tokens", "Number of generation tokens processed.")]] Histogram generation_len;
    [[=Metric("vllm:request_max_num_generation_tokens",
              "Histogram of maximum number of requested generation tokens.")]] Histogram max_generation;
    [[=Metric("vllm:request_params_n", "Histogram of the n request parameter.")]] Histogram n_param;
    [[=Metric("vllm:request_params_max_tokens", "Histogram of the max_tokens request parameter.")]]
    Histogram max_tokens_param;
    [[=Metric("vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds.")]] Histogram ttft;
    [[=Metric("vllm:inter_token_latency_seconds", "Histogram of inter-token latency in seconds.")]] Histogram itl;
    [[=Metric("vllm:request_time_per_output_token_seconds",
              "Histogram of time_per_output_token_seconds per request.")]] Histogram tpot;
    [[=Metric("vllm:e2e_request_latency_seconds", "Histogram of e2e request latency in seconds.")]] Histogram e2e;
    [[=Metric("vllm:request_queue_time_seconds", "Histogram of time spent in WAITING phase for request.")]]
    Histogram queue;
    [[=Metric("vllm:request_inference_time_seconds", "Histogram of time spent in RUNNING phase for request.")]]
    Histogram inference;
    [[=Metric("vllm:request_prefill_time_seconds", "Histogram of time spent in PREFILL phase for request.")]]
    Histogram prefill;
    [[=Metric("vllm:request_decode_time_seconds", "Histogram of time spent in DECODE phase for request.")]]
    Histogram decode;
    [[=Metric("vllm:spec_decode_num_drafts_total", "Number of spec decoding drafts.")]] Counter drafts;
    [[=Metric("vllm:spec_decode_num_draft_tokens_total", "Number of draft tokens.")]] Counter draft_tokens;
    [[=Metric("vllm:spec_decode_num_accepted_tokens_total", "Number of accepted tokens.")]] Counter accepted;
    [[=Metric("vllm:spec_decode_num_accepted_tokens_per_pos_total", "Accepted tokens per draft position.")]]
    PositionCounters accepted_at;
  };

  // The series `key`'s requests record into: the one set unless keyed, else the name's (made on its first use).
  Series& of(const std::string& key);

  std::string labels_;   // model_name="...",engine="0"
  std::string parallel_;
  uint32_t max_model_len_;
  bool keyed_;
  mutable std::mutex mu_;   // the keyed series' list (a set, once made, is never moved or dropped)
  std::vector<std::pair<std::string, std::unique_ptr<Series>>> series_;
};

}  // namespace server
