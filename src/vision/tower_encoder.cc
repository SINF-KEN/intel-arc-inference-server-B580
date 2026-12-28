#include "vision/tower_encoder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "runtime/vision/vision_tower.h"
#include "server/sha256.h"
#include "vision/image.h"

namespace vision {
namespace {

runtime::vision::VisionDesc checked_desc(const std::string& snapshot, const ProcessorConfig& cfg) {
  const auto d = runtime::vision::vision_desc(snapshot);
  check_tower_processor_compatibility(d.patch, d.temporal, d.merge, cfg);
  return d;
}

// What the daemon keeps of past encodes - the budget the in-process backend keeps too
// (cli::VisionSide::kKeptBytes): a chat client sends the whole history every turn, and an image
// already seen is neither decoded nor encoded again. The key is the digest of the bytes the client
// sent with the bounds it asked for, because one image's features depend on both.
constexpr size_t kKeptBytes = size_t(512) << 20;

struct Bounds {
  uint32_t min_pixels = 0, max_pixels = 0;
  bool operator==(const Bounds&) const = default;
};

struct Kept {
  std::array<uint8_t, 32> key;
  Bounds bounds;
  DaemonEncodeResult result;
};

class TowerEncoder : public Encoder {
 public:
  TowerEncoder(l0::Context& ctx, const std::string& snapshot_dir, uint32_t max_pixels, uint32_t min_pixels)
      : cfg_(configure(processor_config(snapshot_dir), max_pixels, min_pixels)),
        desc_(checked_desc(snapshot_dir, cfg_)),
        tower_(ctx, snapshot_dir, desc_, cfg_.max_pixels / (cfg_.patch * cfg_.patch)) {
    caps_.name = "qwen-vit";
    caps_.hidden = desc_.out_hidden;
    caps_.merge = cfg_.merge;
    caps_.max_tokens = cfg_.max_pixels / (cfg_.patch * cfg_.patch) / (cfg_.merge * cfg_.merge);
    caps_.patch = cfg_.patch;
    caps_.temporal_patch = cfg_.temporal_patch;
    caps_.model_id = snapshot_identity(snapshot_dir);
    caps_.processor_id = processor_identity(cfg_);
  }

  const Capabilities& capabilities() const override { return caps_; }

  std::optional<DaemonEncodeResult> lookup(const std::array<uint8_t, 32>& image_digest, uint32_t min_pixels,
                                           uint32_t max_pixels) override {
    return lookup_key(image_digest, bounds_for(min_pixels, max_pixels));
  }

  DaemonEncodeResult encode(std::span<const uint8_t> image, uint32_t min_pixels, uint32_t max_pixels) override {
    const std::array<uint8_t, 32> key = server::sha256(image.data(), image.size());
    const Bounds bounds = bounds_for(min_pixels, max_pixels);
    if (auto hit = lookup_key(key, bounds)) return *hit;
    // A request may shrink the area the processor sizes into, never widen it past what the tower's
    // scratch was sized for; the floor is one image token's pixels, as the processor's own is.
    const uint32_t token = cfg_.patch * cfg_.merge * cfg_.patch * cfg_.merge;
    if (bounds.min_pixels < token)
      throw std::invalid_argument("min_pixels " + std::to_string(bounds.min_pixels) + " is below one image token's " +
                                  std::to_string(token) + " pixels");
    if (bounds.max_pixels > cfg_.max_pixels)
      throw std::invalid_argument("this daemon encodes images of at most " + std::to_string(cfg_.max_pixels) +
                                  " pixels; this request asked for at most " + std::to_string(bounds.max_pixels) +
                                  ": the server and the daemon want the same largest image (--vision-max-pixels, "
                                  "--max-pixels)");
    if (bounds.max_pixels < bounds.min_pixels)
      throw std::invalid_argument("min_pixels " + std::to_string(bounds.min_pixels) + " is above max_pixels " +
                                  std::to_string(bounds.max_pixels));
    ProcessorConfig c = cfg_;
    c.min_pixels = bounds.min_pixels;
    c.max_pixels = bounds.max_pixels;

    const auto seconds = [](std::chrono::steady_clock::time_point t0) {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto t_decode = std::chrono::steady_clock::now();
    const Patches p = preprocess(decode_image(image), c);
    const double decode_s = seconds(t_decode);
    // The scale-up rounds each side up to the patch grid, so an image may come out a little over
    // max_pixels when the two bounds are close; the tower's scratch is the line it may not cross.
    if (uint64_t(p.grid_t) * p.grid_h * p.grid_w > tower_.max_patches())
      throw std::invalid_argument("the image is sized to " + std::to_string(p.grid_h * c.patch) + " x " +
                                  std::to_string(p.grid_w * c.patch) + " pixels, over this daemon's largest image, " +
                                  std::to_string(cfg_.max_pixels) + " pixels: send a smaller image or lower " +
                                  "--vision-min-pixels");
    auto features = std::make_shared<std::vector<uint16_t>>(size_t(p.tokens(c.merge)) * desc_.out_hidden);
    const auto t_tower = std::chrono::steady_clock::now();
    tower_.encode(p.bf16.data(), p.grid_t, p.grid_h, p.grid_w, features->data());
    const double tower_s = seconds(t_tower);
    std::print(stderr, "vision: an image of {:d} x {:d} patches, {:d} tokens, encoded in {:.1f} ms\n", p.grid_h,
               p.grid_w, p.tokens(c.merge), tower_.last_ms());

    DaemonEncodeResult r;
    r.grid_t = p.grid_t;
    r.grid_h = p.grid_h;
    r.grid_w = p.grid_w;
    r.digest = p.digest;  // what the tower saw: the same prefix-cache key the in-process tower hands
    r.features = std::move(features);
    kept_.emplace_front(Kept{key, bounds, r});
    bytes_ += kept_.front().result.features->size() * 2;
    while (bytes_ > kKeptBytes && kept_.size() > 1) {
      bytes_ -= kept_.back().result.features->size() * 2;
      kept_.pop_back();
    }
    r.decode_s = decode_s;   // after the kept copy, whose times stay 0
    r.tower_s = tower_s;
    return r;
  }

 private:
  Bounds bounds_for(uint32_t min_pixels, uint32_t max_pixels) const {
    return {min_pixels != 0 ? min_pixels : cfg_.min_pixels, max_pixels != 0 ? max_pixels : cfg_.max_pixels};
  }

  std::optional<DaemonEncodeResult> lookup_key(const std::array<uint8_t, 32>& key, const Bounds& bounds) {
    for (auto it = kept_.begin(); it != kept_.end(); ++it)
      if (it->key == key && it->bounds == bounds) {
        kept_.splice(kept_.begin(), kept_, it);
        DaemonEncodeResult r = kept_.front().result;
        r.cache_hit = true;
        return r;
      }
    return std::nullopt;
  }

  // The checkpoint's limits, lowered to the daemon's flags (0: the checkpoint's own) - the same clip
  // cli::VisionSide::config applies from b70-serve's flags, its refusals named for the daemon's own.
  static ProcessorConfig configure(ProcessorConfig c, uint32_t max_pixels, uint32_t min_pixels) {
    const uint32_t token = c.patch * c.merge * c.patch * c.merge;
    if (min_pixels != 0) {
      if (min_pixels < token)
        throw std::runtime_error("--min-pixels " + std::to_string(min_pixels) + " is below one image token's " +
                                 std::to_string(token) + " pixels; give at least that");
      c.min_pixels = min_pixels;
    }
    if (max_pixels != 0) c.max_pixels = std::min(c.max_pixels, max_pixels);
    if (c.max_pixels < c.min_pixels)
      throw std::runtime_error("this daemon's largest image, " + std::to_string(c.max_pixels) + " pixels, is below its " +
                               "smallest, " + std::to_string(c.min_pixels) + "; widen --max-pixels or lower --min-pixels");
    return c;
  }

  ProcessorConfig cfg_;
  runtime::vision::VisionDesc desc_;
  runtime::vision::VisionTower tower_;
  Capabilities caps_;
  std::list<Kept> kept_;  // most recently used first
  size_t bytes_ = 0;
};

}  // namespace

std::unique_ptr<Encoder> make_tower_encoder(l0::Context& ctx, const std::string& snapshot_dir, uint32_t max_pixels,
                                            uint32_t min_pixels) {
  return std::make_unique<TowerEncoder>(ctx, snapshot_dir, max_pixels, min_pixels);
}

}  // namespace vision
