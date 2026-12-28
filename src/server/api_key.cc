#include "server/api_key.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <print>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "server/anthropic.h"
#include "server/sha256.h"

namespace server {

namespace {

using Digest = std::array<uint8_t, 32>;

Digest digest(const std::string& s) { return sha256(s.data(), s.size()); }

// Every byte compared whatever the first difference, over digests of one length: the time says nothing of the key.
bool same(const Digest& a, const Digest& b) {
  uint8_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff |= a[i] ^ b[i];
  return diff == 0;
}

// The token of "Bearer <token>" (the scheme in any case, as RFC 9110 has it); nullopt for any other value.
std::optional<std::string> bearer(const std::string& value) {
  if (value.size() < 7 || value[6] != ' ') return std::nullopt;
  for (size_t i = 0; i < 6; ++i)
    if (std::tolower(static_cast<unsigned char>(value[i])) != "bearer"[i]) return std::nullopt;
  return value.substr(7);
}

std::optional<Digest> from_hex(std::string_view hex) {
  if (hex.size() != 64) return std::nullopt;
  Digest d;
  for (size_t i = 0; i < d.size(); ++i) {
    const char* p = hex.data() + 2 * i;
    if (!std::isxdigit(static_cast<unsigned char>(p[0])) || !std::isxdigit(static_cast<unsigned char>(p[1])))
      return std::nullopt;
    (void)std::from_chars(p, p + 2, d[i], 16);
  }
  return d;
}

bool name_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-'; }

// The file as read now: its modification time (ns) and size; nullopt when it cannot be read.
std::optional<std::pair<int64_t, uint64_t>> stamp(const std::string& path) {
  std::error_code ec;
  const auto t = std::filesystem::last_write_time(path, ec);
  if (ec) return std::nullopt;
  const uint64_t size = std::filesystem::file_size(path, ec);
  if (ec) return std::nullopt;
  return std::pair{int64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count()), size};
}

std::vector<ApiKey> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error(std::format("--api-keys {}: cannot read the file", path));
  std::ostringstream text;
  text << in.rdbuf();
  try {
    std::vector<ApiKey> keys = parse_api_keys(text.str());
    if (keys.empty()) throw std::runtime_error("no key in the file");
    return keys;
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(std::format("--api-keys {}: {}", path, e.what()));
  }
}

}  // namespace

std::vector<ApiKey> parse_api_keys(std::string_view text) {
  std::vector<ApiKey> keys;
  size_t line_no = 0;
  for (size_t at = 0; at < text.size();) {
    const size_t end = std::min(text.find('\n', at), text.size());
    const std::string line(text.substr(at, end - at));
    at = end + 1;
    ++line_no;
    std::istringstream words(line);
    std::vector<std::string> w;
    for (std::string word; words >> word;) w.push_back(word);
    if (w.empty() || w[0][0] == '#') continue;
    const auto bad = [&](const std::string& why) {
      return std::runtime_error(std::format("line {}: {}", line_no, why));
    };
    if (w.size() < 2) throw bad("a key line is `<name> <sha256 hex> [max_concurrent=N] [tokens_per_minute=N]`");
    ApiKey key;
    key.name = w[0];
    if (!std::all_of(key.name.begin(), key.name.end(), name_char))
      throw bad("a name is letters, digits, '.', '_' and '-'");
    const std::optional<Digest> hash = from_hex(w[1]);
    if (!hash) throw bad("the key's sha256 is 64 hex digits (printf %s \"$KEY\" | sha256sum)");
    key.sha256 = *hash;
    for (size_t i = 2; i < w.size(); ++i) {
      const size_t eq = w[i].find('=');
      const std::string field = w[i].substr(0, eq);
      uint32_t* value = field == "max_concurrent" ? &key.limits.max_concurrent
                      : field == "tokens_per_minute" ? &key.limits.tokens_per_minute : nullptr;
      if (value == nullptr || eq == std::string::npos) throw bad("unknown field '" + w[i] + "'");
      const char* first = w[i].data() + eq + 1;
      const char* last = w[i].data() + w[i].size();
      const auto [ptr, ec] = std::from_chars(first, last, *value);
      if (ec != std::errc() || ptr != last || first == last || *value == 0)
        throw bad(field + " takes a whole number above 0");
    }
    for (const ApiKey& other : keys) {
      if (other.name == key.name) throw bad("the name '" + key.name + "' is given twice");
      if (other.sha256 == key.sha256) throw bad("'" + key.name + "' has the same key as '" + other.name + "'");
    }
    keys.push_back(std::move(key));
  }
  return keys;
}

KeyUse::KeyUse(std::shared_ptr<const ApiKey> key) : key_(std::move(key)) {}

KeyUse::~KeyUse() { key_->usage->running.fetch_sub(1, std::memory_order_relaxed); }

void KeyUse::spend(uint32_t ids, double now) {
  if (key_->limits.tokens_per_minute == 0) return;
  KeyUsage& u = *key_->usage;
  std::lock_guard<std::mutex> lock(u.mu);
  while (!u.spent.empty() && u.spent.front().first <= now - 60) u.spent.pop_front();
  u.spent.emplace_back(now, ids);
}

std::shared_ptr<ApiKeys> ApiKeys::single(const std::string& key) {
  auto keys = std::make_shared<ApiKeys>();
  ApiKey k;
  k.name = "-";
  k.sha256 = digest(key);
  std::lock_guard<std::mutex> lock(keys->mu_);
  keys->install({std::move(k)});
  return keys;
}

std::shared_ptr<ApiKeys> ApiKeys::load(const std::string& path) {
  auto keys = std::make_shared<ApiKeys>();
  keys->path_ = path;
  const auto at = stamp(path);
  std::vector<ApiKey> read = read_file(path);
  std::lock_guard<std::mutex> lock(keys->mu_);
  if (at) std::tie(keys->mtime_, keys->size_) = *at;
  keys->install(std::move(read));
  return keys;
}

void ApiKeys::install(std::vector<ApiKey> keys) {
  auto next = std::make_shared<std::vector<std::shared_ptr<const ApiKey>>>();
  for (ApiKey& k : keys) {
    auto it = std::find_if(usage_.begin(), usage_.end(), [&](const auto& u) { return u.first == k.name; });
    if (it == usage_.end()) it = usage_.emplace(usage_.end(), k.name, std::make_shared<KeyUsage>());
    k.usage = it->second;
    next->push_back(std::make_shared<const ApiKey>(std::move(k)));
  }
  keys_ = std::move(next);
}

void ApiKeys::reload() {
  std::lock_guard<std::mutex> lock(mu_);
  const auto at = stamp(path_);
  const std::pair<int64_t, uint64_t> now = at.value_or(std::pair<int64_t, uint64_t>{-1, 0});
  if (now == std::pair{mtime_, size_}) return;
  std::tie(mtime_, size_) = now;   // a file that does not read is warned of once, not on every request
  try {
    install(read_file(path_));
    std::print(stderr, "api keys: {} read again, {} keys\n", path_, keys_->size());
  } catch (const std::runtime_error& e) {
    std::print(stderr, "warning: {}; the {} keys read before stay in use\n", e.what(), keys_->size());
  }
}

std::shared_ptr<const ApiKey> ApiKeys::match(const httplib::Request& request, bool messages, bool& sent) {
  if (named()) reload();
  std::shared_ptr<const std::vector<std::shared_ptr<const ApiKey>>> keys;
  {
    std::lock_guard<std::mutex> lock(mu_);
    keys = keys_;
  }
  std::vector<Digest> sent_keys;
  sent = false;
  if (request.has_header("Authorization")) {
    sent = true;
    if (const std::optional<std::string> token = bearer(request.get_header_value("Authorization")))
      sent_keys.push_back(digest(*token));
  }
  if (messages && request.has_header("x-api-key")) {
    sent = true;
    sent_keys.push_back(digest(request.get_header_value("x-api-key")));
  }
  // every key compared, the match taken through a mask: no branch on which one matched
  size_t hit = keys->size();
  for (const Digest& d : sent_keys)
    for (size_t i = 0; i < keys->size(); ++i) {
      const size_t mask = size_t(0) - size_t(same(d, (*keys)[i]->sha256));
      hit = (i & mask) | (hit & ~mask);
    }
  return hit < keys->size() ? (*keys)[hit] : nullptr;
}

std::shared_ptr<KeyUse> ApiKeys::admit(const std::shared_ptr<const ApiKey>& key, double now, std::string& why,
                                       uint32_t& retry_after) {
  KeyUsage& u = *key->usage;
  const KeyLimits& l = key->limits;
  if (l.tokens_per_minute != 0) {
    std::lock_guard<std::mutex> lock(u.mu);
    while (!u.spent.empty() && u.spent.front().first <= now - 60) u.spent.pop_front();
    uint64_t sum = 0;
    for (const auto& s : u.spent) sum += s.second;
    if (sum >= l.tokens_per_minute) {
      // the time the oldest requests' ids leave the minute and the rest fall below the limit
      double free_at = now + 60;
      for (const auto& [t, ids] : u.spent) {
        sum -= ids;
        if (sum < l.tokens_per_minute) {
          free_at = t + 60;
          break;
        }
      }
      retry_after = std::max<uint32_t>(1, uint32_t(std::ceil(free_at - now)));
      why = std::format("key '{}' used its {} tokens a minute: retry in {} s", key->name, l.tokens_per_minute,
                        retry_after);
      return nullptr;
    }
  }
  const uint32_t running = u.running.fetch_add(1, std::memory_order_relaxed);
  if (l.max_concurrent != 0 && running >= l.max_concurrent) {
    u.running.fetch_sub(1, std::memory_order_relaxed);
    retry_after = 1;
    why = std::format("key '{}' already has its {} requests (max_concurrent) running", key->name, l.max_concurrent);
    return nullptr;
  }
  return std::shared_ptr<KeyUse>(new KeyUse(key));
}

std::shared_ptr<ApiKeys> api_keys_setting(const std::optional<std::string>& key_flag, const char* key_env,
                                          const std::optional<std::string>& file_flag, const char* file_env) {
  if (key_flag && key_flag->empty())
    throw std::runtime_error("--api-key needs a key: give --api-key KEY, or drop the flag");
  if (file_flag && file_flag->empty())
    throw std::runtime_error("--api-keys needs a file: give --api-keys FILE, or drop the flag");
  const std::string key = key_flag ? *key_flag : key_env != nullptr ? key_env : "";
  const std::string file = file_flag ? *file_flag : file_env != nullptr ? file_env : "";
  if (!key.empty() && !file.empty())
    throw std::runtime_error("--api-key (or B70_API_KEY) and --api-keys (or B70_API_KEYS_FILE) both give keys: "
                             "give one of them");
  if (!file.empty()) return ApiKeys::load(file);
  if (!key.empty()) return ApiKeys::single(key);
  return nullptr;
}

void refuse_api_key(httplib::Response& response, bool messages, bool sent) {
  response.status = 401;
  response.set_header("WWW-Authenticate", "Bearer");
  if (messages) {
    response.set_content(messages_error_body(401, sent ? "invalid x-api-key" : "x-api-key header is required"),
                         "application/json");
    return;
  }
  const char* message = sent ? "Incorrect API key provided." : "Missing API key: send it as Authorization: Bearer KEY.";
  const nlohmann::ordered_json body{
      {"error", {{"message", message}, {"type", "invalid_request_error"}, {"param", nullptr}, {"code", "invalid_api_key"}}}};
  response.set_content(body.dump(), "application/json");
}

void require_api_key(httplib::Server& svr, std::shared_ptr<ApiKeys> keys) {
  if (!keys) return;
  svr.set_pre_routing_handler([keys](const httplib::Request& request, httplib::Response& response) {
    using Result = httplib::Server::HandlerResponse;
    // the probes stay open; /metrics too while the key has no name (named keys' names are their users' data)
    if (request.path == "/health" || request.path == "/ready" || (request.path == "/metrics" && !keys->named()))
      return Result::Unhandled;
    const bool messages = request.path == "/v1/messages" || request.path == "/v1/messages/count_tokens";
    bool sent = false;
    if (keys->match(request, messages, sent)) return Result::Unhandled;
    refuse_api_key(response, messages, sent);
    return Result::Handled;
  });
}

}  // namespace server
