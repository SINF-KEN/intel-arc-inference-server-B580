#pragma once
// b70-serve's keys: --api-key (or B70_API_KEY), one unnamed key, or --api-keys FILE (or B70_API_KEYS_FILE), named keys
// with their own limits. Every request to a route but GET /health and /ready (the probes) - and /metrics while the
// keys are unnamed - must send a key as `Authorization: Bearer <key>`, or gets 401: OpenAI's error with code
// invalid_api_key, or on /v1/messages and its count_tokens the Messages API's authentication_error. Those two routes
// also take the key as `x-api-key: <key>`, as Anthropic clients send it; there either header holding a key is enough.
// A request that sends no key is refused the same way, its message saying the key is missing. Keys are compared
// through their sha256 against every key, in time that depends neither on where they differ nor on which one
// matched; nothing here prints a key.
//
// The file holds one key a line: `<name> <sha256 hex of the key> [max_concurrent=N] [tokens_per_minute=N]`; blank
// lines and lines starting with # are skipped. A name is letters, digits, '.', '_' and '-', each name and hash once.
// The file is read again when its modification time or size changes (checked on every request): a file that does
// not read then keeps the keys in use and prints one warning. A key's limits hold across reloads by its name.
#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace httplib {
struct Request;
struct Response;
class Server;
}

namespace server {

// A key's limits (0: none). max_concurrent: the requests it may have running and queued at once; one more gets 429
// at once. tokens_per_minute: the prompt and output ids its requests that finished in the last 60 s may hold; once
// they reach it, a new request gets 429 with Retry-After the seconds until they fall below it.
struct KeyLimits {
  uint32_t max_concurrent = 0;
  uint32_t tokens_per_minute = 0;
};

// One name's use: kept across reloads, so a reload does not reset a limit.
struct KeyUsage {
  std::atomic<uint32_t> running{0};
  std::mutex mu;
  std::deque<std::pair<double, uint32_t>> spent;   // mu: (steady seconds it finished, its ids), oldest first
};

struct ApiKey {
  std::string name;   // "-" for --api-key's unnamed key
  std::array<uint8_t, 32> sha256{};
  KeyLimits limits;
  std::shared_ptr<KeyUsage> usage;
};

// The file's keys from its text (usage left null); throws std::runtime_error naming the line that does not read.
std::vector<ApiKey> parse_api_keys(std::string_view text);

// A request's hold on its key, from ApiKeys::admit: counts as running until the last copy goes.
class KeyUse {
 public:
  ~KeyUse();
  KeyUse(const KeyUse&) = delete;
  KeyUse& operator=(const KeyUse&) = delete;
  const std::string& name() const { return key_->name; }
  // the request's prompt and output ids, for tokens_per_minute
  void spend(uint32_t ids, double now);

 private:
  friend class ApiKeys;
  explicit KeyUse(std::shared_ptr<const ApiKey> key);   // the key's running count already taken
  std::shared_ptr<const ApiKey> key_;
};

class ApiKeys {
 public:
  // --api-key's key, unnamed and without limits.
  static std::shared_ptr<ApiKeys> single(const std::string& key);
  // --api-keys FILE; throws std::runtime_error with a one-line reason when the file does not read or holds no key.
  static std::shared_ptr<ApiKeys> load(const std::string& path);

  bool named() const { return !path_.empty(); }

  // The key the request sends (Bearer; on the Messages routes, `messages`, also x-api-key), null when none matches;
  // `sent`: a key was sent. Reloads the file first when it changed.
  std::shared_ptr<const ApiKey> match(const httplib::Request& request, bool messages, bool& sent);

  // A matched key's admission at `now` (steady seconds): the request's KeyUse, or null with `why` and `retry_after`
  // (seconds) when a limit refuses it.
  static std::shared_ptr<KeyUse> admit(const std::shared_ptr<const ApiKey>& key, double now, std::string& why,
                                       uint32_t& retry_after);

 private:
  void reload();
  void install(std::vector<ApiKey> keys);   // mu_ held

  std::string path_;   // empty: the unnamed key
  std::mutex mu_;
  std::shared_ptr<const std::vector<std::shared_ptr<const ApiKey>>> keys_;   // mu_
  std::vector<std::pair<std::string, std::shared_ptr<KeyUsage>>> usage_;       // mu_: every name seen
  int64_t mtime_ = 0;   // mu_: the file as last read (or last refused): its modification time (ns) and size
  uint64_t size_ = 0;
};

// The keys the server checks: --api-key's (the flag's value when given - an empty one is refused - else B70_API_KEY's,
// `key_env`, when set and not empty), or --api-keys' file (the flag's, else B70_API_KEYS_FILE's); null: no check.
// Both a key and a file refused, as an empty --api-keys; the file's errors as ApiKeys::load's.
std::shared_ptr<ApiKeys> api_keys_setting(const std::optional<std::string>& key_flag, const char* key_env,
                                          const std::optional<std::string>& file_flag, const char* file_env);

// The 401 for a request whose key matched none (`sent`) or that sent none, in its route's error shape (`messages`).
void refuse_api_key(httplib::Response& response, bool messages, bool sent);

// Puts the check in front of every route of `svr` (its pre-routing handler); null `keys` leaves `svr` as it was.
void require_api_key(httplib::Server& svr, std::shared_ptr<ApiKeys> keys);

}  // namespace server
