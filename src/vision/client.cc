#include "vision/client.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

#include "server/sha256.h"

namespace vision {
namespace {

std::array<uint8_t, 32> unhex_digest(const std::string& s) {
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::array<uint8_t, 32> d{};
  if (s.size() != 2 * d.size()) throw ProtocolError("vision: sidecar digest is not 64 hex digits");
  for (size_t i = 0; i < d.size(); ++i) {
    const int hi = nibble(s[2 * i]), lo = nibble(s[2 * i + 1]);
    if (hi < 0 || lo < 0) throw ProtocolError("vision: sidecar digest is not hex");
    d[i] = static_cast<uint8_t>(hi << 4 | lo);
  }
  return d;
}

// The hello's fields with the protocol's words for a malformed hello: which field is missing or of
// another type. nlohmann names a missing key but never the field of a type error, and neither
// says the sidecar's hello is what broke.
const nlohmann::json& want(const nlohmann::json& o, const char* name) {
  if (!o.is_object())
    throw ProtocolError(std::string("vision: the sidecar hello has no object to read ") + name + " from");
  const auto it = o.find(name);
  if (it == o.end()) throw ProtocolError(std::string("vision: the sidecar hello has no ") + name);
  return *it;
}

template <class T>
T want_as(const nlohmann::json& o, const char* name) {
  try {
    return want(o, name).get<T>();
  } catch (const nlohmann::json::type_error&) {
    throw ProtocolError(std::string("vision: the sidecar hello's ") + name + " is of another type");
  }
}

// The daemon listens before its tower is loaded and answers a hello after it: a load takes seconds.
constexpr std::chrono::seconds kHelloWait{60};

Handshake greet_connection(Connection& conn, uint32_t& seq) {
  Handshake hello;
  try {
    const uint32_t greeting_seq = ++seq;
    conn.limit_receive(kHelloWait);
    conn.send_json(kHelloReq, greeting_seq, {{"protocol", kProtocol}, {"digest_lookup", true}});
    Frame f;
    // The answer must carry the greeting's own sequence, as every later response does: a hello that
    // answers some other exchange is not this connection's hello.
    if (!conn.recv(f) || f.kind != kHelloRes || f.seq != greeting_seq)
      throw ProtocolError("vision: no hello from the sidecar");
    conn.limit_receive(std::chrono::seconds(0));   // an encode waits its turn behind other images' runs
    const auto j = f.json();
    if (j.contains("error"))
      throw std::runtime_error("vision: the sidecar refused the handshake: " + want_as<std::string>(j, "error"));
    hello.protocol = want_as<uint32_t>(j, "protocol");
    hello.device_index = want_as<uint32_t>(want(j, "device"), "index");
    hello.device_name = want_as<std::string>(want(j, "device"), "name");
    hello.vram_bytes = want_as<uint64_t>(want(j, "device"), "vram_bytes");
    const auto& encoder = want(j, "encoder");
    hello.encoder.name = want_as<std::string>(encoder, "name");
    hello.encoder.hidden = want_as<uint32_t>(encoder, "hidden");
    hello.encoder.merge = want_as<uint32_t>(encoder, "merge");
    hello.encoder.max_tokens = want_as<uint32_t>(encoder, "max_tokens");
    hello.encoder.patch = encoder.contains("patch") ? want_as<uint32_t>(encoder, "patch") : 0;
    hello.encoder.temporal_patch = encoder.contains("temporal_patch") ? want_as<uint32_t>(encoder, "temporal_patch") : 0;
    hello.encoder.model_id = encoder.contains("model_id") ? want_as<std::string>(encoder, "model_id") : "";
    hello.encoder.processor_id = encoder.contains("processor_id") ? want_as<std::string>(encoder, "processor_id") : "";
    hello.digest_lookup = j.contains("digest_lookup") ? want_as<bool>(j, "digest_lookup") : false;
    if (hello.protocol != kProtocol)
      throw std::runtime_error("vision: sidecar speaks protocol " + std::to_string(hello.protocol) +
                               ", this build speaks " + std::to_string(kProtocol));
    return hello;
  } catch (...) {
    // A malformed or refused greeting leaves no synchronized stream to retry on.
    conn.close();
    throw;
  }
}

bool same_encoder(const Handshake& a, const Handshake& b) {
  return a.protocol == b.protocol && a.encoder == b.encoder;
}

bool same_handshake(const Handshake& a, const Handshake& b) {
  return a.protocol == b.protocol && a.device_index == b.device_index && a.device_name == b.device_name &&
         a.vram_bytes == b.vram_bytes && a.encoder == b.encoder && a.digest_lookup == b.digest_lookup;
}

}  // namespace

struct SidecarClient::ConnectionState {
  std::unique_ptr<Connection> conn;
  Handshake hello;
  uint32_t seq = 0;
  bool busy = false;  // guarded by SidecarClient::mu_
};

SidecarClient::SidecarClient(const std::string& socket_path) : path_(socket_path) {
  auto state = std::make_shared<ConnectionState>();
  initialize(state);
  hello_ = state->hello;
  connections_.push_back(std::move(state));
}

SidecarClient::~SidecarClient() = default;

SidecarClient::Lease::~Lease() noexcept { owner.release(state, healthy); }

void SidecarClient::initialize(const std::shared_ptr<ConnectionState>& state) const {
  state->conn = std::make_unique<Connection>(Connection::connect_to(path_));
  state->hello = greet_connection(*state->conn, state->seq);
}

std::shared_ptr<SidecarClient::ConnectionState> SidecarClient::acquire() {
  std::unique_lock<std::mutex> lock(mu_);
  for (;;) {
    cv_.wait(lock, [&] { return !reconnecting_; });
    if (closed_) throw std::runtime_error("vision: the sidecar connection is closed; reconnect() first");
    for (auto& state : connections_)
      if (!state->busy && state->conn) {
        state->busy = true;
        ++active_;
        return state;
      }
    if (connections_.size() < kMaxConnections) {
      // Reserve the slot before dropping the lock. The greeting can then overlap other requests and
      // other greetings, while reconnect()/bye() still wait for this reservation through active_.
      auto state = std::make_shared<ConnectionState>();
      state->busy = true;
      connections_.push_back(state);
      ++active_;
      auto discard = [&] {
        connections_.erase(std::remove(connections_.begin(), connections_.end(), state), connections_.end());
        state->busy = false;
        state->conn.reset();
        --active_;
        discard_idle();
        cv_.notify_all();
      };  // mu_ is held at both call sites
      lock.unlock();
      try {
        initialize(state);
      } catch (...) {
        lock.lock();
        // A greeting failure is a connection failure too. Do not leave the rest of the pool looking
        // usable when the endpoint may have changed or the daemon may have gone away.
        closed_ = true;
        discard();
        throw;
      }
      lock.lock();
      const bool was_closed = closed_;
      const bool compatible = same_handshake(state->hello, hello_);
      if (was_closed || !compatible) {
        closed_ = true;
        discard();
        if (was_closed)
          throw std::runtime_error("vision: the sidecar connection is closed; reconnect() first");
        throw ProtocolError("vision: the sidecar handshake changed; reconnect() first");
      }
      cv_.notify_all();
      return state;
    }
    cv_.wait(lock);
  }
}

void SidecarClient::discard_idle() noexcept {
  for (auto it = connections_.begin(); it != connections_.end();) {
    if ((*it)->busy) {
      ++it;
      continue;
    }
    (*it)->conn.reset();
    it = connections_.erase(it);
  }
}

void SidecarClient::release(const std::shared_ptr<ConnectionState>& state, bool healthy) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  state->busy = false;
  --active_;
  if (!healthy) closed_ = true;
  if (closed_ && !reconnecting_) {
    // A failed stream must not leave healthy-looking siblings open while every new acquisition is
    // rejected. Busy siblings finish their current round trip and are discarded by their leases.
    state->conn.reset();
    discard_idle();
  } else if (!healthy) {
    // reconnect()/bye() still own the remaining streams and will close or say bye to them.
    state->conn.reset();
    connections_.erase(std::remove(connections_.begin(), connections_.end(), state), connections_.end());
  }
  cv_.notify_all();
}

void SidecarClient::fail() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  closed_ = true;
  discard_idle();
  cv_.notify_all();
}

Handshake SidecarClient::handshake() const {
  std::lock_guard<std::mutex> lock(mu_);
  return hello_;
}

void SidecarClient::reconnect() {
  std::lock_guard<std::mutex> control(control_mu_);
  reconnect_impl(nullptr);
}

void SidecarClient::ensure_connected(const Handshake& expected, bool force) {
  std::lock_guard<std::mutex> control(control_mu_);
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (bye_) throw std::runtime_error("vision: the sidecar connection is closed; reconnect() first");
    if (!force && !closed_ && same_encoder(hello_, expected)) return;
  }
  reconnect_impl(&expected);
}

void SidecarClient::reconnect_impl(const Handshake* expected) {
  std::unique_lock<std::mutex> lock(mu_);
  reconnecting_ = true;
  closed_ = true;
  cv_.notify_all();
  cv_.wait(lock, [&] { return active_ == 0; });
  auto old = std::move(connections_);
  connections_.clear();
  lock.unlock();
  for (auto& state : old)
    if (state->conn) state->conn->close();

  std::shared_ptr<ConnectionState> fresh;
  try {
    fresh = std::make_shared<ConnectionState>();
    initialize(fresh);
    if (expected != nullptr && !same_encoder(fresh->hello, *expected))
      throw ProtocolError("vision: the sidecar on " + path_ + " changed encoder on reconnect; refusing it");
    lock.lock();
    connections_.push_back(fresh);
    hello_ = fresh->hello;
    closed_ = false;
    bye_ = false;
    reconnecting_ = false;
    cv_.notify_all();
  } catch (...) {
    if (!lock.owns_lock()) lock.lock();
    if (fresh) {
      connections_.erase(std::remove(connections_.begin(), connections_.end(), fresh), connections_.end());
      fresh->conn.reset();
    }
    reconnecting_ = false;
    closed_ = true;
    cv_.notify_all();
    throw;
  }
}

EncodeResult SidecarClient::encode(std::span<const uint8_t> image, uint32_t min_pixels, uint32_t max_pixels) {
  Lease lease{*this, acquire()};
  auto& state = *lease.state;
  auto& conn = *state.conn;
  try {
    Frame f;
    uint32_t seq = ++state.seq;
    if (state.hello.digest_lookup) {
      // The cache key is the hash of the encoded image, not the tower's patch digest in the answer.
      conn.send_json(kLookupReq, seq,
                     {{"image_sha256", server::sha256_hex(image.data(), image.size())},
                      {"min_pixels", min_pixels},
                      {"max_pixels", max_pixels}});
      if (!conn.recv(f) || f.seq != seq || (f.kind != kLookupRes && f.kind != kEncodeRes))
        throw ProtocolError("vision: no cache lookup answer from the sidecar");
      if (f.kind == kLookupRes) {
        const auto lookup = f.json();
        if (lookup.value("no_memory", false)) throw SidecarNoMemory();
        if (lookup.contains("error"))
          throw SidecarRefused("vision: sidecar refused the image: " + lookup.at("error").get<std::string>());
        if (lookup.at("hit").get<bool>())
          throw ProtocolError("vision: a lookup hit did not return the encode answer");
        // A miss is complete at kLookupRes. The ordinary encode exchange needs a new sequence;
        // neither its request nor its body may reuse the lookup sequence.
        seq = ++state.seq;
        conn.send_json(kEncodeReq, seq, {{"min_pixels", min_pixels}, {"max_pixels", max_pixels}});
        conn.send(kBodyReq, seq, image);
        if (!conn.recv(f) || f.kind != kEncodeRes || f.seq != seq)
          throw ProtocolError("vision: no encode answer after the cache lookup");
      }
      // A hit is already kEncodeRes under the lookup sequence; its body uses that same sequence.
    } else {
      conn.send_json(kEncodeReq, seq, {{"min_pixels", min_pixels}, {"max_pixels", max_pixels}});
      conn.send(kBodyReq, seq, image);
      if (!conn.recv(f) || f.kind != kEncodeRes || f.seq != seq)
        throw ProtocolError("vision: no encode answer from the sidecar");
    }

    const auto j = f.json();
    if (j.value("no_memory", false)) throw SidecarNoMemory();
    if (j.contains("error")) throw SidecarRefused("vision: sidecar refused the image: " + j.at("error").get<std::string>());
    EncodeResult r;
    r.digest = unhex_digest(j.at("digest").get<std::string>());
    r.grid_t = j.at("grid_t").get<uint32_t>();
    r.grid_h = j.at("grid_h").get<uint32_t>();
    r.grid_w = j.at("grid_w").get<uint32_t>();
    const uint32_t tokens = j.at("tokens").get<uint32_t>(), hidden = j.at("hidden").get<uint32_t>();
    r.cache_hit = j.at("cache_hit").get<bool>();
    r.decode_s = j.value("decode_s", 0.0);
    r.tower_s = j.value("tower_s", 0.0);
    if (hidden == 0 || size_t(tokens) > (kMaxPayload / sizeof(uint16_t)) / hidden)
      throw ProtocolError("vision: feature rows are too large or have a zero hidden size");
    const Capabilities& encoder = state.hello.encoder;
    if (hidden != encoder.hidden || encoder.merge == 0 ||
        tokens != uint64_t(r.grid_t) * (r.grid_h / encoder.merge) * (r.grid_w / encoder.merge))
      throw ProtocolError("vision: the sidecar's answer does not match its hello or its own grid");
    r.features.resize(size_t(tokens) * hidden);
    std::span<uint16_t> rows(r.features);
    uint8_t body_kind = 0;
    uint32_t body_seq = 0;
    // The socket writes the little-endian bf16 bytes straight into this vector. There is no Frame
    // payload allocation and no per-word conversion loop on the receive path.
    if (!conn.recv_into(body_kind, body_seq, std::as_writable_bytes(rows)) || body_kind != kBodyRes || body_seq != seq)
      throw ProtocolError("vision: no feature rows after the encode answer");
    lease.healthy = true;
    return r;
  } catch (const SidecarRefused&) {
    // A per-image refusal is a complete response; the connection is still synchronized.
    lease.healthy = true;
    throw;
  } catch (const SidecarNoMemory&) {
    lease.healthy = true;   // as complete a response as a refusal
    throw;
  } catch (...) {
    // A short frame, a bad length or a socket error can leave unread bytes on the stream.
    lease.healthy = false;
    fail();
    throw;
  }
}

bool SidecarClient::ping() {
  try {
    Lease lease{*this, acquire()};
    auto& state = *lease.state;
    try {
      const uint32_t seq = ++state.seq;
      state.conn->send(kPing, seq, {});
      Frame f;
      if (!state.conn->recv(f) || f.kind != kPong || f.seq != seq)
        throw ProtocolError("vision: no pong from the sidecar");
      lease.healthy = true;
      return true;
    } catch (...) {
      lease.healthy = false;
      fail();
      return false;
    }
  } catch (...) {
    return false;
  }
}

void SidecarClient::bye() {
  std::lock_guard<std::mutex> control(control_mu_);
  std::unique_lock<std::mutex> lock(mu_);
  reconnecting_ = true;
  closed_ = true;
  bye_ = true;
  cv_.notify_all();
  cv_.wait(lock, [&] { return active_ == 0; });
  auto old = std::move(connections_);
  connections_.clear();
  lock.unlock();
  for (auto& state : old) {
    if (!state->conn) continue;
    try {
      state->conn->send(kBye, ++state->seq, {});
    } catch (...) {
      // A daemon that is already gone has nothing left to be told; the hangup says the same.
    }
    state->conn->close();
  }
  lock.lock();
  reconnecting_ = false;
  cv_.notify_all();
}

}  // namespace vision
