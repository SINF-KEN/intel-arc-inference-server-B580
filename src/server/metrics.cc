#include "server/metrics.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <type_traits>

namespace server {

std::string escape_label(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  for (char c : value) {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else out += c;
  }
  return out;
}

std::string label(std::string_view key, std::string_view value) {
  return std::string(key) + "=\"" + escape_label(value) + "\"";
}

std::string number(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0 ? "+Inf" : "-Inf";
  std::string s = std::format("{}", v);
  if (s.find_first_of(".en") == std::string::npos) s += ".0";
  return s;
}

void write_head(std::string& out, std::string_view name, std::string_view help, std::string_view type) {
  out += std::format("# HELP {} {}\n# TYPE {} {}\n", name, help, name, type);
}

void write_sample(std::string& out, std::string_view name, std::string_view labels, double value) {
  out += name;
  if (!labels.empty()) out += std::format("{{{}}}", labels);
  out += ' ';
  out += number(value);
  out += '\n';
}

Histogram::Histogram(std::vector<double> bounds)
    : bounds_(std::move(bounds)), counts_(std::make_unique<std::atomic<uint64_t>[]>(bounds_.size() + 1)) {}

void Histogram::observe(double v) {
  // the first bound at or above v (Prometheus buckets are `le`), else +Inf
  const size_t i = static_cast<size_t>(std::lower_bound(bounds_.begin(), bounds_.end(), v) - bounds_.begin());
  counts_[i].fetch_add(1, std::memory_order_relaxed);
  sum_.fetch_add(v, std::memory_order_relaxed);
}

void Histogram::write(std::string& out, std::string_view name, std::string_view labels) const {
  const std::string sep = labels.empty() ? "" : ",";
  // _count is the +Inf bucket's: both from the same reads, so a scrape during an observe stays consistent
  uint64_t cumulative = 0;
  for (size_t i = 0; i <= bounds_.size(); ++i) {
    cumulative += counts_[i].load(std::memory_order_relaxed);
    const std::string le = label("le", i < bounds_.size() ? number(bounds_[i]) : "+Inf");
    write_sample(out, std::string(name) + "_bucket", std::string(labels) + sep + le, double(cumulative));
  }
  write_sample(out, std::string(name) + "_count", labels, double(cumulative));
  write_sample(out, std::string(name) + "_sum", labels, sum());
}

std::vector<double> request_latency_buckets() {
  return {0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0,
          960.0, 1920.0, 7680.0};
}

std::vector<double> time_to_first_token_buckets() {
  return {0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0,
          2.5,   5.0,   7.5,  10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0};
}

std::vector<double> inter_token_latency_buckets() {
  return {0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0};
}

std::vector<double> request_tokens_buckets(uint32_t max_model_len) {
  std::vector<double> out;
  for (double scale = 1;; scale *= 10) {
    for (double m : {1.0, 2.0, 5.0}) {
      if (m * scale > max_model_len) return out;
      out.push_back(m * scale);
    }
  }
}

std::string mode_of(std::string_view parallel) {
  // the lead of the description ("tp - ...", "replica - ...", "1 card, ...")
  std::string mode(parallel.substr(0, std::min(parallel.find(" - "), parallel.find(','))));
  if (mode == "1") mode = "1 card";
  return mode;
}

void write_info(std::string& out, std::string_view labels, std::string_view parallel) {
  const std::string mode = mode_of(parallel);
  write_head(out, "b70:info", "The serving mode (b70-serve --parallel as resolved) and the engine's version.", "gauge");
  write_sample(out, "b70:info",
               std::string(labels) + "," + label("mode", mode) + "," + label("parallel", parallel) + "," +
                   label("version", B70_VERSION),
               1);
}

void Counter::write(std::string& out, std::string_view name, std::string_view labels) const {
  write_sample(out, name, labels, double(get()));
}

void ReasonCounters::add(std::string_view reason) {
  for (size_t i = 0; i < std::size(kFinishedReasons); ++i)
    if (reason == kFinishedReasons[i]) return by[i].add(1);
  by[3].add(1);   // an unknown reason counts as an error
}

void ReasonCounters::write(std::string& out, std::string_view name, std::string_view labels) const {
  for (size_t i = 0; i < std::size(kFinishedReasons); ++i)
    by[i].write(out, name, std::string(labels) + "," + label("finished_reason", kFinishedReasons[i]));
}

void PositionCounters::add(uint32_t drafted, uint32_t accepted) {
  for (uint32_t i = 0; i < std::min(accepted, kPositions); ++i) at[i].add(1);
  const uint32_t n = std::min(drafted, kPositions);
  uint32_t seen = positions.load(std::memory_order_relaxed);
  while (seen < n && !positions.compare_exchange_weak(seen, n, std::memory_order_relaxed)) {
  }
}

void PositionCounters::write(std::string& out, std::string_view name, std::string_view labels) const {
  for (uint32_t i = 0; i < positions.load(std::memory_order_relaxed); ++i)
    at[i].write(out, name, std::string(labels) + "," + label("position", std::to_string(i)));
}

Metrics::Series::Series(uint32_t max_model_len)
    : prompt_len(request_tokens_buckets(max_model_len)),
      generation_len(request_tokens_buckets(max_model_len)),
      max_generation(request_tokens_buckets(max_model_len)),
      n_param({1, 2, 5, 10, 20}),
      max_tokens_param(request_tokens_buckets(max_model_len)),
      ttft(time_to_first_token_buckets()),
      itl(inter_token_latency_buckets()),
      tpot(inter_token_latency_buckets()),
      e2e(request_latency_buckets()),
      queue(request_latency_buckets()),
      inference(request_latency_buckets()),
      prefill(request_latency_buckets()),
      decode(request_latency_buckets()) {}

Metrics::Metrics(std::string model_name, uint32_t max_model_len, std::string parallel, bool keyed)
    : labels_(label("model_name", model_name) + "," + label("engine", "0")),
      parallel_(std::move(parallel)),
      max_model_len_(max_model_len),
      keyed_(keyed) {
  if (!keyed_) series_.emplace_back("", std::make_unique<Series>(max_model_len_));
}

Metrics::Series& Metrics::of(const std::string& key) {
  if (!keyed_) return *series_[0].second;
  std::lock_guard<std::mutex> lock(mu_);
  for (auto& [name, s] : series_)
    if (name == key) return *s;
  return *series_.emplace_back(key, std::make_unique<Series>(max_model_len_)).second;
}

void Metrics::finished(const Request& r) {
  Series& s = of(r.key);
  s.success.add(r.reason);
  s.prompt_tokens.add(r.prompt_tokens);
  s.generation_tokens.add(r.generation_tokens);
  if (r.prefix_cache) {
    s.prefix_queries.add(r.prompt_tokens);
    s.prefix_hits.add(std::min(r.cached_tokens, r.prompt_tokens));
  }
  // vLLM's intervals: queued to scheduled, scheduled to the first token (prefill), the first token to the last
  // (decode), scheduled to the last (inference); a request with no token ends its prefill at its end.
  const double first = r.first_token != 0 ? r.first_token : r.finished;
  if (r.first_token != 0) s.ttft.observe(r.first_token - r.arrived);
  s.e2e.observe(r.finished - r.arrived);
  s.queue.observe(r.scheduled - r.arrived);
  s.prefill.observe(first - r.scheduled);
  s.decode.observe(r.finished - first);
  s.inference.observe(r.finished - r.scheduled);
  s.tpot.observe(r.generation_tokens > 1 ? (r.finished - first) / (r.generation_tokens - 1) : 0.0);
  s.prompt_len.observe(r.prompt_tokens);
  s.generation_len.observe(r.generation_tokens);
  s.max_generation.observe(r.generation_tokens);   // vLLM's: the most of a request's n choices (n is always 1 here)
  if (r.max_tokens) s.max_tokens_param.observe(*r.max_tokens);
  s.n_param.observe(1);
}

void Metrics::failed(const char* reason, const std::string& key) {
  of(key).success.add(reason);
}

void Metrics::spec_step(uint32_t drafted, uint32_t kept, const std::string& key) {
  if (drafted == 0) return;   // vLLM counts a draft only where tokens were proposed
  Series& s = of(key);
  const uint32_t accepted = std::min(kept, drafted);
  s.drafts.add(1);
  s.draft_tokens.add(drafted);
  s.accepted.add(accepted);
  s.accepted_at.add(drafted, accepted);
}

void Metrics::inter_token(double seconds, const std::string& key) { of(key).itl.observe(seconds); }

std::string Metrics::text(const State& s, std::optional<uint64_t> trace_spans_dropped) const {
  std::string out;
  const auto gauge = [&](const char* name, const char* help, double v) {
    write_head(out, name, help, "gauge");
    write_sample(out, name, labels_, v);
  };
  gauge("vllm:num_requests_running", "Number of requests in model execution batches.", s.running);
  gauge("vllm:num_requests_waiting", "Number of requests waiting to be processed.", s.waiting);
  gauge("vllm:kv_cache_usage_perc", "KV-cache usage. 1 means 100 percent usage.", s.kv_usage);
  // each set with its labels; the lock held only to copy the list, not while the text is written
  std::vector<std::pair<std::string, const Series*>> sets;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& [name, set] : series_)
      sets.emplace_back(keyed_ ? labels_ + "," + label("key", name) : labels_, set.get());
  }
  template for (constexpr std::meta::info m : std::define_static_array(
                    std::meta::nonstatic_data_members_of(^^Series, std::meta::access_context::unchecked()))) {
    constexpr Metric metric = std::meta::extract<Metric>(std::meta::annotations_of_with_type(m, ^^Metric)[0]);
    write_head(out, metric.name, metric.help, std::remove_cvref_t<decltype(sets[0].second->[:m:])>::kType);
    for (const auto& [labels, set] : sets) set->[:m:].write(out, metric.name, labels);
  }
  if (trace_spans_dropped) {
    write_head(out, "b70:trace_spans_dropped_total", "Trace spans dropped: the OTLP export queue was full.", "counter");
    write_sample(out, "b70:trace_spans_dropped_total", labels_, double(*trace_spans_dropped));
  }
  write_info(out, labels_, parallel_);
  return out;
}

}  // namespace server
