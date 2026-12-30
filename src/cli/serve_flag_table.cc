// b70-serve's flags by what a model is (cli/serve_flag_table.h).
#include "cli/serve_flag_table.h"

#include <algorithm>
#include <array>
#include <format>
#include <stdexcept>
#include <string_view>

#include "common/enum_reflect.h"

namespace cli::serve {

namespace {

using Given = std::optional<std::string>;

Given text(const std::string& v, const char* unset) { return v != unset ? Given(v) : std::nullopt; }
template <class T>
Given arg(const cli::flags::Arg<T>& a) {
  if (!a.given) return std::nullopt;
  if constexpr (std::is_same_v<T, std::string>) return a.value;
  else if constexpr (std::is_enum_v<T>) return std::string(common::enum_name(a.value));
  else return std::to_string(a.value);
}
Given flag(bool on) { return on ? Given("") : std::nullopt; }

constexpr auto W = FlagScope::Writes;
constexpr auto C = FlagScope::Chat;
constexpr auto P = FlagScope::Pictures;
constexpr auto N = FlagScope::Named;

const std::array kTable{
    FlagRow{"--request-timeout",
            [](const Flags& f) { return f.request_timeout != 0 ? Given(std::to_string(f.request_timeout)) : std::nullopt; },
            W,
            "it answers a request whole, with no partial output to end early on"},
    FlagRow{"--kv-cache", [](const Flags& f) { return text(f.kv_cache, ""); }, W,
            "it answers from one read of the request and keeps no K/V cache"},
    FlagRow{"--vision", [](const Flags& f) { return text(f.vision, "off"); }, P,
            "it takes no image parts"},
    FlagRow{"--vision-max-pixels", [](const Flags& f) { return arg(f.vision_max_pixels); }, P,
            "it takes no image parts"},
    FlagRow{"--vision-sidecar", [](const Flags& f) { return text(f.vision_sidecar, ""); }, P,
            "it takes no image parts"},
    FlagRow{"--vision-min-pixels", [](const Flags& f) { return arg(f.vision_min_pixels); }, P,
            "it takes no image parts"},
    FlagRow{"--limit-mm-per-prompt", [](const Flags& f) { return arg(f.limit_mm_per_prompt); }, P,
            "it takes no image parts"},
    FlagRow{"--host-experts",
            [](const Flags& f) {
              return f.host_experts.value != "auto" ? Given(f.host_experts.value) : std::nullopt;
            },
            N, "it keeps every weight on the cards"},
    FlagRow{"--ram-gb", [](const Flags& f) { return arg(f.ram_gb); }, N, "it has no host RAM budget option"},
    FlagRow{"--n-gram-location",
            [](const Flags& f) { return f.n_gram_location.value != cli::NGramLocation::Auto ? arg(f.n_gram_location) : std::nullopt; }, N,
            "it has no n-gram table"},
    FlagRow{"--deterministic", [](const Flags& f) { return flag(f.deterministic); }, W,
            "it reads every request whole, so an answer is always a cold run's"},
    FlagRow{"--spec", [](const Flags& f) { return text(f.spec, "auto"); }, W,
            "it answers from one read of the request and drafts nothing"},
    FlagRow{"--spec-max", [](const Flags& f) { return arg(f.spec_max); }, W,
            "it answers from one read of the request and drafts nothing"},
    FlagRow{"--draft-model", [](const Flags& f) { return arg(f.draft_model); }, W,
            "it answers from one read of the request and drafts nothing"},
    FlagRow{"--prefix-cache-gb", [](const Flags& f) { return text(f.prefix_cache_gb, "auto"); }, W,
            "it keeps nothing of a request and has no prefix cache"},
    FlagRow{"--prefix-cache-disk", [](const Flags& f) { return text(f.prefix_cache_disk, ""); }, W,
            "it keeps nothing of a request and has no prefix cache"},
    FlagRow{"--prefix-cache-disk-gb", [](const Flags& f) { return text(f.prefix_cache_disk_gb, "auto"); }, W,
            "it keeps nothing of a request and has no prefix cache"},
    FlagRow{"--prefix-split-last", [](const Flags& f) { return flag(f.prefix_split_last); }, W,
            "it keeps nothing of a request and has no prefix cache"},
    FlagRow{"--session-record", [](const Flags& f) { return flag(f.session_record); }, W,
            "it writes no ids to record"},
    FlagRow{"--session-lookup", [](const Flags& f) { return flag(f.session_lookup); }, W,
            "it answers from one read of the request and drafts nothing"},
    FlagRow{"--reasoning-budget", [](const Flags& f) { return text(f.reasoning_budget, "-1"); }, C,
            "it does not reason before it answers"},
    FlagRow{"--override-generation-config", [](const Flags& f) { return text(f.override_generation_config, ""); }, W,
            "it samples nothing"},
    FlagRow{"--thinking-key-file", [](const Flags& f) { return text(f.thinking_key_file, ""); }, C,
            "it writes no thinking blocks to sign"},
    FlagRow{"--log-requests", [](const Flags& f) { return text(f.log_requests, ""); }, C,
            "requests on its own routes are not logged to files"},
};

// What a model without a scope's property is, as its refusals say it; null: it has the property.
const char* lacks(const ModelFlags& m, FlagScope scope) {
  switch (scope) {
    case FlagScope::Writes: return m.writes ? nullptr : "writes no text";
    case FlagScope::Chat: return m.chat ? nullptr : "serves no chat routes";
    case FlagScope::Pictures: return m.pictures ? nullptr : "reads no images";
    case FlagScope::Named: break;
  }
  return nullptr;
}

}  // namespace

std::span<const FlagRow> flag_table() { return kTable; }

std::vector<std::string> check_flags(const Flags& f, const ModelFlags& m) {
  std::vector<std::string> lines;
  for (const FlagRow& row : kTable) {
    if (!row.given(f)) continue;
    const std::string_view name = row.name;
    if (row.scope != FlagScope::Named) {
      if (const char* const what = lacks(m, row.scope))
        throw std::runtime_error(std::format("{}: {} {}: {}; drop the flag", name, m.model, what, row.why));
      continue;
    }
    if (std::ranges::any_of(m.takes, [&](const char* t) { return name == t; })) continue;
    lines.push_back(std::format("{} has no effect on {} ({})", name, m.model, row.why));
  }
  return lines;
}

}  // namespace cli::serve
