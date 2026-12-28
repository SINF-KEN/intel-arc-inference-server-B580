#pragma once
// The framing b70-visiond and its client speak (docs/20-vision-sidecar.md): frames over one blocking
// AF_UNIX stream. Every frame is a 16-byte header and a payload; control payloads are JSON documents,
// body payloads are raw bytes. Little-endian throughout - a same-host socket, both ends x86-64 today,
// spelled out so a second host architecture cannot read the frames wrong silently.
#include <sys/types.h>

#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace vision {

static_assert(std::endian::native == std::endian::little,
              "vision feature rows require a little-endian host");

// The protocol both ends speak; a mismatch is refused at the handshake, before any pixel travels.
// Digest lookup is an optional extension of this version, negotiated by the hello rather than by a
// version bump: a peer that does not advertise it uses the plain encode exchange.
inline constexpr uint32_t kProtocol = 1;

// 'B', 'V', '1', 0 read little-endian.
inline constexpr uint32_t kFrameMagic = 0x00315642u;

// A payload past this is a broken or hostile peer, not a big image: bf16 features for a 1080p image
// are ~10 MB, and the 1 GiB cap sits three orders above the largest request the pixel bounds allow.
inline constexpr uint32_t kMaxPayload = 1u << 30;

enum Kind : uint8_t {
  kHelloReq = 1,   // -> {protocol, digest_lookup?}: each end refuses the other's protocol if it differs
  kHelloRes = 2,   // <- {protocol, digest_lookup?, device, encoder} (client.cc's Handshake)
  kEncodeReq = 3,  // -> {min_pixels, max_pixels}; the image follows in a kBodyReq frame
  kBodyReq = 4,    // -> raw encoded-image bytes
  kEncodeRes = 5,  // <- {digest, grid_t, grid_h, grid_w, tokens, hidden, cache_hit, decode_s, tower_s}, or
                   //    {error} naming why, with no_memory: true when the daemon's host has no room for it
  kBodyRes = 6,    // <- bf16 feature rows [tokens][hidden], little-endian
  kPing = 7,       // -> empty; answered kPong with the same seq
  kPong = 8,       // <- empty
  kBye = 9,        // -> empty: the client is done; the daemon keeps listening for the next one
  kLookupReq = 10, // -> {image_sha256, min_pixels, max_pixels}; no image body follows
  kLookupRes = 11, // <- {hit: false}, or kEncodeRes' {error}; a hit is the ordinary kEncodeRes + kBodyRes instead
};

class ProtocolError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// A connected AF_UNIX SOCK_STREAM, owned. One thread drives a connection at a time. The daemon can
// have several such streams, while its encoder mutex keeps the tower itself one image at a time.
class Connection {
 public:
  explicit Connection(int fd) : fd_(fd) {}
  ~Connection();
  // connect(2), naming the path in the error. A daemon not up yet is the caller's problem to retry:
  // the launcher of b70-visiond decides when the other process may start asking.
  static int connect_to(const std::string& path);

  // Send the header and payload as one scatter/gather write, resuming with adjusted iovecs after a short write.
  void send(uint8_t kind, uint32_t seq, std::span<const uint8_t> payload);
  void send_json(uint8_t kind, uint32_t seq, const nlohmann::json& body) {
    const std::string text = body.dump();
    send(kind, seq, {reinterpret_cast<const uint8_t*>(text.data()), text.size()});
  }
  // False on a clean close at a frame boundary; a short or corrupt frame is a ProtocolError.
  bool recv(class Frame& out);
  // Receive a payload straight into caller-owned storage. A length mismatch is a ProtocolError; the
  // caller must close the stream because the unread payload remains on it.
  bool recv_into(uint8_t& kind, uint32_t& seq, std::span<std::byte> out);
  // Bound every read from here on: one that waits longer throws std::system_error (ETIMEDOUT). 0: no bound.
  void limit_receive(std::chrono::milliseconds limit);
  void close();
  // The peer process credential for an AF_UNIX stream, used to verify owned-daemon startup.
  pid_t peer_pid() const;

  Connection(const Connection&) = delete;
  Connection& operator=(const Connection&) = delete;

 private:
  int fd_;
};

struct Frame {
  uint8_t kind = 0;
  uint32_t seq = 0;
  std::vector<uint8_t> payload;
  // The payload as a JSON document; a body frame's bytes are not, and calling this on one is the
  // caller mixing up its own protocol. The string_view is load-bearing: nlohmann reads a byte
  // container itself as CBOR, and these payloads are UTF-8 text.
  nlohmann::json json() const {
    return nlohmann::json::parse(std::string_view(reinterpret_cast<const char*>(payload.data()), payload.size()));
  }
};

}  // namespace vision
