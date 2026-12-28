#include "vision/encoder.h"

#include <chrono>
#include <list>
#include <new>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>

#include "server/sha256.h"  // header-only FIPS 180-4, the same one the session store digests with

namespace vision {
namespace {

uint64_t splitmix64(uint64_t& x) {
  const uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  uint64_t r = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  r = (r ^ (r >> 27)) * 0x94d049bb133111ebULL;
  return r ^ (r >> 31);
}

struct DigestHash {
  size_t operator()(const std::array<uint8_t, 32>& d) const noexcept {
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x |= uint64_t(d[i]) << (8 * i);
    return static_cast<size_t>(splitmix64(x));
  }
};

class FakeEncoder final : public Encoder {
 public:
  const Capabilities& capabilities() const override { return caps_; }

  std::optional<DaemonEncodeResult> lookup(const std::array<uint8_t, 32>& image_digest, uint32_t min_pixels,
                                           uint32_t max_pixels) override {
    (void)min_pixels;  // the fixed grid ignores the bounds on purpose: the stand-in sizes nothing
    (void)max_pixels;
    if (const auto hit = cache_.find(image_digest); hit != cache_.end()) {
      order_.splice(order_.begin(), order_, hit->second.it);  // most recent first
      DaemonEncodeResult r = hit->second.result;
      r.cache_hit = true;
      return r;
    }
    return std::nullopt;
  }

  DaemonEncodeResult encode(std::span<const uint8_t> image, uint32_t min_pixels, uint32_t max_pixels) override {
    (void)min_pixels;  // the fixed grid ignores the bounds on purpose: the stand-in sizes nothing
    (void)max_pixels;
    const std::array<uint8_t, 32> digest = server::sha256(image.data(), image.size());
    if (auto hit = lookup(digest, min_pixels, max_pixels)) return *hit;
    const std::string_view text(reinterpret_cast<const char*>(image.data()), image.size());
    if (text == "fake:refuse") throw std::invalid_argument("the stand-in refuses this image");
    if (text == "fake:no memory") throw std::bad_alloc();
    if (text == "fake:fault") throw std::runtime_error("the stand-in's card is lost");
    const bool slow = text == "fake:slow";
    if (slow) std::this_thread::sleep_for(std::chrono::duration<double>(kFakeSlowSeconds));
    DaemonEncodeResult r;
    r.digest = digest;
    r.grid_t = 1;
    r.grid_h = r.grid_w = 4;  // 16 cells, 4 rows after the 2x2 merge
    const uint32_t tokens = r.grid_t * r.grid_h * r.grid_w / (caps_.merge * caps_.merge);
    // bf16 values in [1, 2): the top 16 bits of a float whose mantissa carries 13 bits of the stream.
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x |= uint64_t(digest[i]) << (8 * i);
    auto features = std::make_shared<std::vector<uint16_t>>(tokens * caps_.hidden);
    for (auto& v : *features) {
      const uint32_t bits = 0x3f800000u | ((splitmix64(x) % 8192) << 13);
      v = static_cast<uint16_t>(bits >> 16);
    }
    r.features = std::move(features);
    // An LRU of eight results - a few MB of stand-in rows: enough for a test to see the second request
    // answered from the cache and a long chat history to cycle without growth. The tower's real cache
    // sits at the same seam and is sized off the spare memory of the card it runs on.
    if (cache_.size() >= 8) {
      cache_.erase(order_.back());
      order_.pop_back();
    }
    order_.push_front(digest);
    cache_.emplace(digest, Entry{order_.begin(), r});
    r.decode_s = kFakeDecodeSeconds;   // after the cache's copy, whose times stay 0
    r.tower_s = slow ? kFakeSlowSeconds : 0;
    return r;
  }

 private:
  struct Entry {
    std::list<std::array<uint8_t, 32>>::iterator it;  // this digest's place in order_
    DaemonEncodeResult result;
  };
  Capabilities caps_{"fake", 64, 2, 0, 0, 0, "", ""};
  std::list<std::array<uint8_t, 32>> order_;  // digests, most recent first
  std::unordered_map<std::array<uint8_t, 32>, Entry, DigestHash> cache_;
};

}  // namespace

std::unique_ptr<Encoder> make_fake_encoder() { return std::make_unique<FakeEncoder>(); }

}  // namespace vision
