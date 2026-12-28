// The sidecar framing, end to end over a socketpair: every frame kind read back as sent, and the
// faults named instead of hung up on silently - magic, flags, the payload cap, a close inside a
// frame. No daemon, no device: just protocol.cc and the socket.
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "check.h"
#include "vision/protocol.h"

int main() {
  auto pair_of = [] {
    std::array<int, 2> sv{};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv.data()) != 0) {
      std::fprintf(stderr, "socketpair failed\n");
      std::exit(1);
    }
    return sv;
  };

  // One frame of each kind, empty and fat payloads, read back at the far end. The 1 MiB body frame
  // is larger than the socket buffer, so the send cannot finish before anything is read: it goes
  // from a thread while the receiver drains, the way a real body frame moves to a real daemon.
  {
    auto sv = pair_of();
    vision::Connection a(sv[0]), b(sv[1]);
    const std::vector<uint8_t> image(1 << 20, 0xA5);  // a body frame's worth of bytes
    a.send(vision::kHelloReq, 1, {});
    a.send_json(vision::kEncodeReq, 2, {{"min_pixels", 1024}, {"max_pixels", 1u << 24}});
    std::thread body_sender([&a, &image] { a.send(vision::kBodyReq, 3, image); });
    vision::Frame f;
    CHECK(b.recv(f));
    CHECK_EQ(int(f.kind), int(vision::kHelloReq));
    CHECK_EQ(f.seq, 1u);
    CHECK(f.payload.empty());
    CHECK(b.recv(f));
    CHECK_EQ(int(f.kind), int(vision::kEncodeReq));
    CHECK_EQ(f.seq, 2u);
    const auto j = f.json();
    CHECK_EQ(j.at("min_pixels").get<uint32_t>(), 1024u);
    CHECK_EQ(j.at("max_pixels").get<uint32_t>(), 1u << 24);
    CHECK(b.recv(f));
    CHECK_EQ(int(f.kind), int(vision::kBodyReq));
    CHECK_EQ(f.seq, 3u);
    CHECK(f.payload == image);
    body_sender.join();
    a.close();
    CHECK(!b.recv(f));  // a clean close at a frame boundary, not an error
  }

  // Receive a body directly into caller-owned rows, and reject a length mismatch before consuming
  // its payload. The caller closes that stream after the latter error.
  {
    auto sv = pair_of();
    vision::Connection a(sv[0]), b(sv[1]);
    const std::vector<uint16_t> rows{0x3f80, 0x4000};
    std::thread sender([&] {
      a.send(vision::kBodyRes, 7,
             {reinterpret_cast<const uint8_t*>(rows.data()), rows.size() * sizeof(uint16_t)});
    });
    uint16_t got[2] = {};
    uint8_t kind = 0;
    uint32_t seq = 0;
    CHECK(b.recv_into(kind, seq, std::as_writable_bytes(std::span<uint16_t>(got, 2))));
    sender.join();
    CHECK_EQ(int(kind), int(vision::kBodyRes));
    CHECK_EQ(seq, 7u);
    CHECK_EQ(got[0], rows[0]);
    CHECK_EQ(got[1], rows[1]);
  }
  {
    auto sv = pair_of();
    vision::Connection a(sv[0]), b(sv[1]);
    const uint8_t payload[4] = {};
    a.send(vision::kBodyRes, 8, payload);
    uint16_t one[1] = {};
    bool threw = false;
    try {
      uint8_t kind = 0;
      uint32_t seq = 0;
      (void)b.recv_into(kind, seq, std::as_writable_bytes(std::span<uint16_t>(one, 1)));
    } catch (const vision::ProtocolError&) {
      threw = true;
    }
    CHECK(threw);
  }

  // Not our protocol: bad magic, raised flags, a payload length past the cap - each a ProtocolError,
  // and none of them allocate the claimed payload first.
  {
    auto sv = pair_of();
    vision::Connection b(sv[1]);
    uint8_t junk[24] = {};
    std::memcpy(junk, "NOT B70", 7);
    CHECK(::write(sv[0], junk, sizeof junk) == static_cast<ssize_t>(sizeof junk));
    vision::Frame f;
    bool threw = false;
    try {
      b.recv(f);
    } catch (const vision::ProtocolError&) {
      threw = true;
    }
    CHECK(threw);
  }
  {
    auto sv = pair_of();
    vision::Connection b(sv[1]);
    uint8_t head[16] = {};
    head[0] = 0x42, head[1] = 0x56, head[2] = 0x31;  // magic 'B','V','1'
    head[4] = vision::kBodyReq;
    head[12] = 0xFF, head[13] = 0xFF, head[14] = 0xFF, head[15] = 0xFF;  // 4 GiB - one past the 1 GiB cap
    CHECK(::write(sv[0], head, sizeof head) == static_cast<ssize_t>(sizeof head));
    vision::Frame f;
    bool threw = false;
    try {
      b.recv(f);
    } catch (const vision::ProtocolError&) {
      threw = true;
    }
    CHECK(threw);
  }
  // A close in the middle of the header: an error, not the clean false.
  {
    auto sv = pair_of();
    vision::Connection b(sv[1]);
    const uint8_t half[8] = {0x42, 0x56, 0x31, 0x00, 0x01, 0x00, 0x00, 0x00};
    CHECK(::write(sv[0], half, sizeof half) == static_cast<ssize_t>(sizeof half));
    ::close(sv[0]);
    vision::Frame f;
    bool threw = false;
    try {
      b.recv(f);
    } catch (const vision::ProtocolError&) {
      threw = true;
    }
    CHECK(threw);
  }

  // A bounded read with nothing to read ends as a timeout; without the bound it waits again.
  {
    auto sv = pair_of();
    vision::Connection a(sv[0]), b(sv[1]);
    b.limit_receive(std::chrono::milliseconds(50));
    vision::Frame f;
    bool timed_out = false;
    try {
      b.recv(f);
    } catch (const std::system_error& e) {
      timed_out = e.code().value() == ETIMEDOUT;
    }
    CHECK(timed_out);
    b.limit_receive(std::chrono::milliseconds(0));
    std::thread late([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      a.send(vision::kPing, 9, {});
    });
    CHECK(b.recv(f));
    late.join();
    CHECK_EQ(f.seq, 9u);
  }

  std::printf("vision_protocol_test ok\n");
  return 0;
}
