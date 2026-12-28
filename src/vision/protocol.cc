#include "vision/protocol.h"

#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <system_error>

namespace vision {
namespace {

// The header, 16 bytes: magic, kind, flags, reserved, seq, payload length - all little-endian.
void put_le(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
uint32_t get_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16 |
         static_cast<uint32_t>(p[3]) << 24;
}

[[noreturn]] void read_failed() {
  // EAGAIN on a blocking socket: limit_receive()'s bound has passed
  throw std::system_error(errno == EAGAIN ? ETIMEDOUT : errno, std::system_category(), "vision: read");
}

struct Header {
  uint8_t kind = 0;
  uint32_t seq = 0;
  uint32_t len = 0;
};

bool read_header(int fd, Header& out) {
  uint8_t head[16];
  for (size_t off = 0; off < 16;) {
    const ssize_t n = ::read(fd, head + off, 16 - off);
    if (n < 0) {
      if (errno == EINTR) continue;  // a signal is not a broken connection; the read simply begins again
      read_failed();
    }
    if (n == 0 && off == 0) return false;  // clean close at a frame boundary
    if (n == 0) throw ProtocolError("vision: peer closed inside a frame header");
    off += static_cast<size_t>(n);
  }
  if (get_le(head) != kFrameMagic || head[5] != 0 || head[6] != 0 || head[7] != 0)
    throw ProtocolError("vision: not a b70-visiond frame (bad magic or flags)");
  const uint32_t len = get_le(head + 12);
  if (len > kMaxPayload) throw ProtocolError("vision: frame payload of " + std::to_string(len) + " bytes is past the cap");
  out.kind = head[4];
  out.seq = get_le(head + 8);
  out.len = len;
  return true;
}

void read_exact(int fd, void* data, size_t len) {
  auto* p = static_cast<uint8_t*>(data);
  for (size_t off = 0; off < len;) {
    const ssize_t n = ::read(fd, p + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      read_failed();
    }
    if (n == 0) throw ProtocolError("vision: peer closed inside a frame");
    off += static_cast<size_t>(n);
  }
}

}  // namespace

Connection::~Connection() { close(); }

void Connection::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void Connection::limit_receive(std::chrono::milliseconds limit) {
  timeval tv{};
  tv.tv_sec = limit.count() / 1000;
  tv.tv_usec = limit.count() % 1000 * 1000;
  if (::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv) != 0)
    throw std::system_error(errno, std::system_category(), "vision: SO_RCVTIMEO");
}

pid_t Connection::peer_pid() const {
  if (fd_ < 0) throw std::system_error(EBADF, std::system_category(), "vision: peer_pid on closed socket");
  ucred cred{};
  socklen_t len = sizeof cred;
  if (::getsockopt(fd_, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0)
    throw std::system_error(errno, std::system_category(), "vision: SO_PEERCRED");
  return cred.pid;
}

int Connection::connect_to(const std::string& path) {
  if (path.size() + 1 > sizeof(sockaddr_un::sun_path))
    throw std::runtime_error("vision: socket path too long: " + path);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) throw std::system_error(errno, std::system_category(), "vision: socket()");
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, path.data(), path.size());
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    const int e = errno;
    ::close(fd);
    throw std::system_error(e, std::system_category(), "vision: connect " + path);
  }
  return fd;
}

void Connection::send(uint8_t kind, uint32_t seq, std::span<const uint8_t> payload) {
  if (payload.size() > kMaxPayload)
    throw std::runtime_error("vision: refusing to send a " + std::to_string(payload.size()) + "-byte frame");
  uint8_t head[16];
  put_le(head, kFrameMagic);
  head[4] = kind;
  head[5] = 0;  // flags
  head[6] = head[7] = 0;
  put_le(head + 8, seq);
  put_le(head + 12, static_cast<uint32_t>(payload.size()));

  // MSG_NOSIGNAL: a peer that died mid-write raises SIGPIPE, and the default disposition of that is death.
  // The header and body are separate iovecs, so the usual frame needs one sendmsg rather than two send
  // calls. EINTR and short writes resume with the unwritten iovec suffixes; no payload copy is made.
  std::span<const uint8_t> head_left{head, sizeof head};
  std::span<const uint8_t> body_left = payload;
  while (!head_left.empty() || !body_left.empty()) {
    iovec iov[2];
    size_t niov = 0;
    if (!head_left.empty()) {
      iov[niov].iov_base = const_cast<uint8_t*>(head_left.data());
      iov[niov].iov_len = head_left.size();
      ++niov;
    }
    if (!body_left.empty()) {
      iov[niov].iov_base = const_cast<uint8_t*>(body_left.data());
      iov[niov].iov_len = body_left.size();
      ++niov;
    }
    msghdr msg{};
    msg.msg_iov = iov;
    msg.msg_iovlen = niov;
    const ssize_t n = ::sendmsg(fd_, &msg, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::system_category(), "vision: send");
    }
    if (n == 0) throw std::runtime_error("vision: send returned zero");
    size_t sent = static_cast<size_t>(n);
    const size_t from_head = sent < head_left.size() ? sent : head_left.size();
    head_left = head_left.subspan(from_head);
    sent -= from_head;
    if (sent != 0) body_left = body_left.subspan(sent);
  }
}

bool Connection::recv(Frame& out) {
  Header h;
  if (!read_header(fd_, h)) return false;
  out.kind = h.kind;
  out.seq = h.seq;
  out.payload.resize(h.len);
  read_exact(fd_, out.payload.data(), out.payload.size());
  return true;
}

bool Connection::recv_into(uint8_t& kind, uint32_t& seq, std::span<std::byte> out) {
  Header h;
  if (!read_header(fd_, h)) return false;
  if (h.len != out.size())
    throw ProtocolError("vision: frame payload of " + std::to_string(h.len) + " bytes, expected " +
                        std::to_string(out.size()));
  kind = h.kind;
  seq = h.seq;
  read_exact(fd_, out.data(), out.size());
  return true;
}

}  // namespace vision
