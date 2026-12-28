#pragma once
// b70-serve's vision side (server::VisionIface) for Muse Glimmer 1.5: image headers probed for merged token counts
// (vision::probe_image, vision::muse_patch_grid), decoded and preprocessed on the host (vision::preprocess_muse:
// Lanczos-3 aspect-preserving resize + temporal-duplicated 14x14 patches), encoded by runtime::vision::MuseTower
// on the card. Each <|patch|> (id 200092) expands to <|image_start|> (200080) + <|patch|> * tokens + <|image_end|>
// (200081).
#include <algorithm>
#include <cstdint>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/vision_side.h"
#include "runtime/vision/muse_tower.h"
#include "server/images.h"
#include "vision/muse_image.h"

namespace cli {

class MuseVisionSide : public server::VisionIface {
 public:
  static vision::MuseProcessorConfig config(const std::string& snapshot) {
    return vision::muse_processor_config(snapshot);
  }
  static uint32_t max_tokens(const vision::MuseProcessorConfig& c, uint32_t max_pixels) {
    const uint32_t tile_px = c.tile() * c.tile();
    if (max_pixels < tile_px)
      throw std::runtime_error("--vision-max-pixels " + std::to_string(max_pixels) + " is below one image token's " +
                               std::to_string(c.tile()) + " x " + std::to_string(c.tile()) + " pixels");
    return std::min(c.max_image_tokens, max_pixels / tile_px);
  }
  static uint32_t max_patches(const runtime::vision::MuseDesc& d, uint32_t tokens) {
    return tokens * d.merge * d.merge;
  }
  static void check_width(const std::string& flag, const std::string& snapshot, uint32_t model_hidden) {
    check_tower_width(flag, runtime::vision::muse_vision_desc(snapshot).text_hidden, model_hidden);
  }
  static size_t planned_bytes(const std::string& snapshot, uint32_t max_pixels) {
    const runtime::vision::MuseDesc d = runtime::vision::muse_vision_desc(snapshot);
    return runtime::vision::weight_bytes(d) +
           runtime::vision::scratch_bytes(d, max_patches(d, max_tokens(config(snapshot), max_pixels)));
  }

  MuseVisionSide(l0::Context& ctx, const std::string& snapshot, uint32_t image_token_id,
                 std::pair<uint32_t, uint32_t> wrap_token_ids, uint32_t max_pixels)
      : cfg_(config(snapshot)),
        desc_(runtime::vision::muse_vision_desc(snapshot)),
        max_tokens_(max_tokens(cfg_, max_pixels)),
        tower_(ctx, snapshot, desc_, max_patches(desc_, max_tokens_)),
        pad_(image_token_id),
        wrap_(wrap_token_ids) {
    if (cfg_.tile() != desc_.tile())
      throw std::runtime_error("processor_config.json tile is " + std::to_string(cfg_.tile()) +
                               " pixels, vision tower expects " + std::to_string(desc_.tile()));
    // The features kept and alive, in pictures of 1,920 x 1,080 (2,691 tokens of 6,656 bf16 values, 35.8 MB): 60 kept
    // (2.1 GB of host memory), as the other models keep, and 8 requests of 64 alive (18.3 GB). A request's own images
    // are bounded sooner by its context: 13,312 bytes a token of max_len.
    const uint64_t picture = uint64_t(2691) * desc_.text_hidden * sizeof(uint16_t);
    kept_limit_ = 60 * picture;
    live_limit_ = 8 * 64 * picture;
  }

  uint32_t pad_id() const override { return pad_; }
  uint32_t merge() const override { return desc_.merge; }
  std::pair<uint32_t, uint32_t> wrap_ids() const override { return wrap_; }
  size_t device_bytes() const { return tower_.device_bytes(); }

 protected:
  Header header(const std::string& url) override {
    const vision::ImageInfo info = vision::probe_image(vision::decode_data_url(url));
    const vision::PatchGrid g = vision::muse_patch_grid(info.height, info.width, cfg_, max_tokens_);
    const uint32_t tokens = g.tokens(cfg_.merge_size);
    // the picture beside the resize's horizontal pass (the picture's rows at the new width) and the resized picture,
    // then beside the resized picture and the patches (2 bytes a value, two frames)
    const uint64_t resized = 3 * uint64_t(g.h) * g.w * cfg_.patch_size * cfg_.patch_size;
    const uint64_t preprocess = 3 * uint64_t(info.width) * info.height + resized +
                                std::max(3 * uint64_t(info.height) * g.w * cfg_.patch_size, 4 * resized);
    return {tokens, std::max(info.peak_bytes, preprocess + (1 << 20)), uint64_t(info.width) * info.height};
  }
  Decoded decode(const std::string& url) override {
    vision::Patches p = vision::preprocess_muse(vision::decode_image(vision::decode_data_url(url)), cfg_, max_tokens_);
    return {{p.grid_t, p.grid_h, p.grid_w, p.digest, nullptr}, std::move(p.bf16), {}};
  }
  std::vector<uint16_t> run(Decoded& d) override {
    const Image& im = d.image;
    const uint32_t tokens = im.grid_t * (im.grid_h / desc_.merge) * (im.grid_w / desc_.merge);
    std::vector<uint16_t> features(size_t(tokens) * desc_.text_hidden);
    tower_.encode(d.patches.data(), im.grid_t, im.grid_h, im.grid_w, features.data());
    std::print(stderr, "vision: an image of {:d} x {:d} patches ({:d} tokens), encoded in {:.1f} ms\n", im.grid_h,
               im.grid_w, tokens, tower_.last_ms());
    return features;
  }

 private:
  vision::MuseProcessorConfig cfg_;
  runtime::vision::MuseDesc desc_;
  uint32_t max_tokens_;
  runtime::vision::MuseTower tower_;
  uint32_t pad_;
  std::pair<uint32_t, uint32_t> wrap_;
};

}  // namespace cli
