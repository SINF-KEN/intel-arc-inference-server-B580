#pragma once
// The text process's side of the sidecar (docs/20-vision-sidecar.md): a small lazy pool of
// connections to b70-visiond, with the handshake held and encode() calls carried across. Thread-safe
// for a server that encodes on its HTTP threads: each connection carries one ordered round trip at
// a time, while overlapping requests use different connections. The daemon still encodes one image
// at a time, so the pool overlaps socket transfers without overlapping tower calls.
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "vision/encoder.h"
#include "vision/protocol.h"

namespace vision {

// The daemon refused this image and said why (one it will not size, a format its decoder rejects):
// the daemon's words, carried across. A caller's error, not the connection's - an invalid_argument,
// so the server answers it with the 400 it gives a refusal from the in-process tower.
class SidecarRefused : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

// The daemon's host has no memory for this image now: the 503 the in-process side's own std::bad_alloc gets.
// A complete answer, so the connection stays, which a std::bad_alloc of this process's own does not promise.
class SidecarNoMemory : public std::bad_alloc {
 public:
  const char* what() const noexcept override { return "vision: the sidecar has no memory for the image"; }
};

struct Handshake {
  uint32_t protocol = 0;
  uint32_t device_index = 0;
  std::string device_name;  // what the sidecar's card calls itself ("fake" in --fake mode)
  uint64_t vram_bytes = 0;  // the sidecar's card, for the vision-on VRAM bar when the two sit apart
  Capabilities encoder;
  // A hello without the field means false: every image takes the plain encode exchange.
  bool digest_lookup = false;
};

class SidecarClient {
 public:
  // Connect and greet. A sidecar that is not up yet is the caller's to retry: like the model load,
  // b70-serve starts after b70-visiond, and a missing sidecar is worth one honest startup error.
  explicit SidecarClient(const std::string& socket_path);
  ~SidecarClient();

  Handshake handshake() const;  // a copy: reconnect() rewrites the greeting while a reader may read it

  // One image's features. `image`: the encoded bytes; min/max_pixels bound the resized area.
  // A daemon-side refusal (an image the encoder rejects) throws SidecarRefused - the daemon's own
  // words, the caller's error - and one that has no memory for the image SidecarNoMemory; a protocol
  // or connection fault throws too - the caller decides whether the sidecar may be restarted.
  EncodeResult encode(std::span<const uint8_t> image, uint32_t min_pixels = 0, uint32_t max_pixels = 0);

  // Is the sidecar still there? False if the round trip failed; the client is then closed, and
  // reconnect() is the way back.
  bool ping();
  // Reconnect and re-greet after a loss - a restarted sidecar, or one told to sit on another card.
  void reconnect();
  // Reconnect after a failure if necessary. The replacement must have the same protocol and encoder
  // identity as `expected`; device, VRAM and digest negotiation may be refreshed. The server uses this
  // before an image encode so a restarted daemon does not require a server restart. An intentional
  // bye() remains terminal until reconnect() is called explicitly.
  void ensure_connected(const Handshake& expected, bool force = false);
  // Tell the daemon this client is done and hang up. The daemon keeps listening for the next one;
  // a plain destruction that skips the word is fine - the daemon reads the hangup the same way.
  void bye();

 private:
  struct ConnectionState;
  // A lease releases its connection on every return and throw. A refused image is healthy; any
  // other failure closes the client so no later request can reuse a stream with unread bytes.
  struct Lease {
    SidecarClient& owner;
    std::shared_ptr<ConnectionState> state;
    bool healthy = false;
    ~Lease() noexcept;
  };

  std::shared_ptr<ConnectionState> acquire();
  void release(const std::shared_ptr<ConnectionState>& state, bool healthy) noexcept;
  void fail() noexcept;
  void discard_idle() noexcept;  // mu_ held; close connections no lease can be using
  void initialize(const std::shared_ptr<ConnectionState>& state) const;
  void reconnect_impl(const Handshake* expected);  // control_mu_ held

  static constexpr size_t kMaxConnections = 4;
  std::string path_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::mutex control_mu_;  // serializes reconnect(), ensure_connected() and bye(), not encode() or ping()
  std::vector<std::shared_ptr<ConnectionState>> connections_;
  Handshake hello_;
  size_t active_ = 0;  // busy or still being greeted connections, mu_
  bool reconnecting_ = false;  // mu_; acquire() waits while a control operation is in progress
  bool closed_ = false;  // mu_; a failed stream or bye() requires reconnect()
  bool bye_ = false;  // mu_; an intentional shutdown is not a recoverable failure
};

}  // namespace vision
