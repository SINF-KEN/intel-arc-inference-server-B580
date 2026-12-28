#include "vision/daemon.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>

#include "common/card_fault.h"
#include "vision/protocol.h"

namespace vision {
namespace {

std::string digest_hex(const std::array<uint8_t, 32>& d) {
  static const char* kHex = "0123456789abcdef";
  std::string s;
  s.reserve(2 * d.size());
  for (const uint8_t b : d) {
    s += kHex[b >> 4];
    s += kHex[b & 15];
  }
  return s;
}

std::array<uint8_t, 32> unhex_digest(const std::string& s) {
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::array<uint8_t, 32> d{};
  if (s.size() != 2 * d.size()) throw ProtocolError("vision: lookup image_sha256 is not 64 hex digits");
  for (size_t i = 0; i < d.size(); ++i) {
    const int hi = nibble(s[2 * i]), lo = nibble(s[2 * i + 1]);
    if (hi < 0 || lo < 0) throw ProtocolError("vision: lookup image_sha256 is not hex");
    d[i] = static_cast<uint8_t>(hi << 4 | lo);
  }
  return d;
}

std::span<const uint8_t> as_bytes(std::span<const uint16_t> v) {
  return {reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(uint16_t)};  // NOLINT: little-endian rows
}

void send_result(Connection& conn, uint32_t seq, const DaemonEncodeResult& r, uint32_t hidden) {
  if (!r.features || hidden == 0 || r.features->size() % hidden != 0 ||
      r.features->size() > kMaxPayload / sizeof(uint16_t))
    throw ProtocolError("vision: encoder returned malformed feature rows");
  conn.send_json(kEncodeRes, seq, {{"digest", digest_hex(r.digest)},
                                   {"grid_t", r.grid_t},
                                   {"grid_h", r.grid_h},
                                   {"grid_w", r.grid_w},
                                   {"tokens", r.features->size() / hidden},
                                   {"hidden", hidden},
                                   {"cache_hit", r.cache_hit},
                                   {"decode_s", r.decode_s},
                                   {"tower_s", r.tower_s}});
  conn.send(kBodyRes, seq, as_bytes(*r.features));
}

}  // namespace

VisionDaemon::VisionDaemon(DaemonOptions options) : shared_(std::make_shared<Shared>(std::move(options))) {}

VisionDaemon::~VisionDaemon() {
  if (listen_fd_ >= 0) ::close(listen_fd_);
  remove_socket();
}

void VisionDaemon::remove_socket() {
  // Only a path we bound is ours to remove. The refusal of a path a live daemon holds throws
  // with our socket fd open and that daemon's name on it: closing ours is right, unlinking
  // there would take the live daemon's pathname from every client that connects from then on.
  if (socket_bound_ && socket_ino_ != 0) {
    struct stat current {};
    if (::lstat(shared_->options.socket_path.c_str(), &current) == 0 &&
        current.st_dev == socket_dev_ && current.st_ino == socket_ino_)
      ::unlink(shared_->options.socket_path.c_str());
  }
}

void VisionDaemon::open() {
  if (!shared_->options.fake) {
    try {
      shared_->ctx = std::shared_ptr<l0::Context>(
          std::make_unique<l0::Context>(shared_->options.device));
    } catch (const std::exception& e) {
      throw std::runtime_error("--device " + std::to_string(shared_->options.device) + ": " + e.what());
    }
  }
  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listen_fd_ < 0) throw std::system_error(errno, std::system_category(), "vision: socket()");
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (shared_->options.socket_path.size() + 1 > sizeof addr.sun_path)
    throw std::runtime_error("vision: socket path too long: " + shared_->options.socket_path);
  std::memcpy(addr.sun_path, shared_->options.socket_path.data(), shared_->options.socket_path.size());
  // The file a dead daemon left behind is replaced; the socket of a live one is not. Unlinking
  // first would take the path from the daemon already serving: the clients connected now would
  // keep it, the clients connecting from then on would get the second daemon, and both handshakes
  // would succeed - a split no client could see. bind answers EADDRINUSE only when the path
  // exists, and a connect to it asks whether anything answers: ECONNREFUSED (a file nobody
  // listens on) and ENOENT (the path left with its daemon) are the only answers that prove it
  // dead, and only then is it unlinked and bind retried. A probe that cannot be made, or that
  // reaches a socket its permissions deny (EACCES, and every other answer), leaves the question
  // open - and an open question never unlinks somebody's pathname. A starter that loses that
  // race finds the path taken too, and refuses the same way.
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    if (errno != EADDRINUSE)
      throw std::system_error(errno, std::system_category(), "vision: bind " + shared_->options.socket_path);
    const int probe = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (probe < 0)
      throw std::system_error(errno, std::system_category(), "vision: probe " + shared_->options.socket_path);
    if (::connect(probe, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0) {
      ::close(probe);
      throw std::runtime_error("vision: a daemon is already listening on " + shared_->options.socket_path);
    }
    const int why = errno;
    ::close(probe);
    if (why != ECONNREFUSED && why != ENOENT)
      throw std::system_error(why, std::system_category(),
                              "vision: not replacing '" + shared_->options.socket_path + "' (cannot tell it is dead)");
    ::unlink(shared_->options.socket_path.c_str());
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0)
      throw std::system_error(errno, std::system_category(), "vision: bind " + shared_->options.socket_path);
  }
  socket_bound_ = true;   // the path answers to this fd from here; its removal at the end is ours
  struct stat bound {};
  if (::lstat(shared_->options.socket_path.c_str(), &bound) != 0)
    throw std::system_error(errno, std::system_category(), "vision: stat bound socket");
  socket_dev_ = bound.st_dev;
  socket_ino_ = bound.st_ino;
  // The daemon serves the user who started it and nobody else: the socket answers 0600 the moment
  // it is reachable, so other users on a shared host cannot drive - or DoS - a card they were not
  // given. A socket file already in place from our own bind is the same inode, and a replaced one
  // is freshly created after this path was unlinked, so every reachable state carries the mode.
  if (::chmod(shared_->options.socket_path.c_str(), 0600) != 0)
    throw std::system_error(errno, std::system_category(), "vision: chmod " + shared_->options.socket_path);
  if (::listen(listen_fd_, 16) != 0)
    throw std::system_error(errno, std::system_category(), "vision: listen " + shared_->options.socket_path);
  // The encoder behind the socket, on the card it now holds: the real tower when one was given,
  // the stand-in otherwise - and the handshake names which, so a server asked for real rows can
  // refuse the stand-in at startup instead of at the first image.
  std::unique_ptr<Encoder> encoder;
  if (shared_->ctx) {
    encoder = shared_->options.make_encoder ? shared_->options.make_encoder(*shared_->ctx) : make_fake_encoder();
  } else {
    if (shared_->options.make_encoder)
      throw std::invalid_argument("vision: --fake cannot use a device encoder factory");
    encoder = make_fake_encoder();
  }
  shared_->encoder = std::shared_ptr<Encoder>(std::move(encoder));
}

std::string VisionDaemon::describe() const {
  std::string s = "b70-visiond: listening on " + shared_->options.socket_path +
                  ", encoder " + shared_->encoder->capabilities().name;
  if (shared_->ctx)
    s += ", device " + std::to_string(shared_->options.device) + " '" + shared_->ctx->name() + "', " +
         std::to_string(shared_->ctx->memory_bytes() / 1000000000ULL) + " GB on it";
  else
    s += ", no device (--fake)";
  return s;
}

void VisionDaemon::run() {
  for (;;) {
    pollfd fds[2] = {{listen_fd_, POLLIN, 0}, {shared_->options.lifeline, 0, 0}};   // poll skips a lifeline of -1
    int ready;
    do {
      ready = ::poll(fds, 2, -1);
    } while (ready < 0 && errno == EINTR);
    if (ready < 0) throw std::system_error(errno, std::system_category(), "vision: poll");
    if (fds[1].revents != 0) {
      // Workers may be inside the driver or a transfer, so nothing is destroyed: the process ends here and
      // the kernel frees the card. The server is gone, so the socket file is this process's to remove.
      remove_socket();
      std::fputs("b70-visiond: the server that started this daemon is gone; the daemon ends\n", stderr);
      std::fflush(stderr);
      std::_Exit(0);
    }
    const pollfd& pfd = fds[0];
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
      throw std::runtime_error("vision: listener poll events " + std::to_string(pfd.revents));
    if (!(pfd.revents & POLLIN)) continue;
    const int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (errno == EINTR || errno == ECONNABORTED) continue;   // the client hung up before its turn
      if (errno == EMFILE || errno == ENFILE) {   // the client stays in the backlog until a connection closes
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        continue;
      }
      throw std::system_error(errno, std::system_category(), "vision: accept");
    }
    try {
      // A connection owns a blocking stream and a worker. The listener remains pollable while that
      // worker waits for a body or a slow peer, so one long-lived client cannot starve the others.
      // The worker owns the shared state, not this daemon object.
      const auto shared = shared_;
      std::thread([shared, fd] {
        try {
          serve(shared, fd);  // the Connection inside closes fd, also on the way out of a throw
        } catch (const std::exception& e) {
          std::print(stderr, "b70-visiond: {}: connection dropped\n", e.what());
        } catch (...) {
          std::print(stderr, "b70-visiond: unknown connection failure\n");
        }
      }).detach();
    } catch (...) {
      ::close(fd);
      throw;
    }
  }
}

void VisionDaemon::serve(const std::shared_ptr<Shared>& shared, int fd) {
  Connection conn(fd);
  nlohmann::json hello;
  hello["protocol"] = kProtocol;
  hello["device"] = {{"index", shared->options.device},
                     {"name", shared->ctx ? shared->ctx->name() : "fake"},
                     {"vram_bytes", shared->ctx ? shared->ctx->memory_bytes() : 0}};
  const auto& caps = shared->encoder->capabilities();
  hello["encoder"] = {{"name", caps.name}, {"hidden", caps.hidden}, {"merge", caps.merge},
                      {"max_tokens", caps.max_tokens}};
  // Real towers advertise the complete identity. The stand-in has none and omits the optional fields.
  if (caps.patch != 0) hello["encoder"]["patch"] = caps.patch;
  if (caps.temporal_patch != 0) hello["encoder"]["temporal_patch"] = caps.temporal_patch;
  if (!caps.model_id.empty()) hello["encoder"]["model_id"] = caps.model_id;
  if (!caps.processor_id.empty()) hello["encoder"]["processor_id"] = caps.processor_id;
  bool greeted = false;
  bool lookup_enabled = false;
  Frame f;

  // Run `call` on the encoder, or answer `kind` with why this image has no result (false; the connection
  // stays). Only the image's own fault and a host without memory for it are answers. Anything else - a card
  // the driver gave up on, first of all - would fail every later image too: the daemon ends, the request
  // sees its stream break, and the server's next image request starts a new daemon.
  auto on_encoder = [&](uint8_t kind, uint32_t seq, auto&& call) {
    nlohmann::json refusal;
    try {
      // Only the encoder call is serialized. Socket writes happen after this lock is released, so
      // one slow client cannot block another client's transfer or cache lookup.
      const std::lock_guard<std::mutex> lock(shared->encoder_mu);
      call(*shared->encoder);
      return true;
    } catch (const std::invalid_argument& e) {
      refusal["error"] = e.what();
    } catch (const std::bad_alloc&) {
      refusal["error"] = "the daemon's host has no memory for this image now";
      refusal["no_memory"] = true;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "b70-visiond: the encoder failed: %s; the daemon ends\n", e.what());
      common::exit_faulted();
    }
    conn.send_json(kind, seq, refusal);
    return false;
  };
  auto encode_and_send = [&](std::span<const uint8_t> image, uint32_t seq, uint32_t min_pixels, uint32_t max_pixels) {
    DaemonEncodeResult r;
    if (on_encoder(kEncodeRes, seq, [&](Encoder& e) { r = e.encode(image, min_pixels, max_pixels); }))
      send_result(conn, seq, r, shared->encoder->capabilities().hidden);
  };

  for (;;) {
    if (!conn.recv(f)) return;  // the client hung up cleanly
    switch (f.kind) {
      case kHelloReq: {
        greeted = false;
        lookup_enabled = false;
        hello.erase("digest_lookup");
        const auto req = f.json();
        const uint32_t protocol = req.value("protocol", 0u);
        if (protocol != kProtocol) {
          conn.send_json(kHelloRes, f.seq, {{"error", "the daemon speaks protocol " + std::to_string(kProtocol) +
                                                      ", this client speaks " + std::to_string(protocol)}});
          break;  // the client hangs up on the mismatch; no greet, so no request is served
        }
        lookup_enabled = req.value("digest_lookup", false);
        if (lookup_enabled) hello["digest_lookup"] = true;
        conn.send_json(kHelloRes, f.seq, hello);
        greeted = true;
      } break;
      case kPing:
        conn.send(kPong, f.seq, {});
        break;
      case kBye:
        return;
      case kEncodeReq: {
        if (!greeted) throw ProtocolError("encode before hello");
        Frame body;
        if (!conn.recv(body) || body.kind != kBodyReq || body.seq != f.seq)
          throw ProtocolError("kEncodeReq was not followed by its body frame");
        const auto req = f.json();
        encode_and_send(body.payload, f.seq, req.at("min_pixels").get<uint32_t>(), req.at("max_pixels").get<uint32_t>());
      } break;
      case kLookupReq: {
        if (!greeted || !lookup_enabled) throw ProtocolError("lookup before digest lookup negotiation");
        const auto req = f.json();
        const auto key = unhex_digest(req.at("image_sha256").get<std::string>());
        const uint32_t min_pixels = req.at("min_pixels").get<uint32_t>();
        const uint32_t max_pixels = req.at("max_pixels").get<uint32_t>();
        std::optional<DaemonEncodeResult> hit;
        if (!on_encoder(kLookupRes, f.seq, [&](Encoder& e) { hit = e.lookup(key, min_pixels, max_pixels); })) break;
        if (hit) {
          // A hit is the ordinary final answer: no image body is requested or sent.
          hit->cache_hit = true;
          send_result(conn, f.seq, *hit, shared->encoder->capabilities().hidden);
        } else {
          // A miss is complete here. The client starts a fresh ordinary encode exchange; do not
          // wait for an image body under this lookup sequence.
          conn.send_json(kLookupRes, f.seq, {{"hit", false}});
        }
      } break;
      default:
        throw ProtocolError("unknown frame kind " + std::to_string(f.kind));
    }
  }
}

}  // namespace vision
