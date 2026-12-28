#pragma once

// b70-serve's vision side (server::VisionIface) for Inkling 2 Mini: an image part's data URL read as far as its header
// for its tiles (vision::probe_image, vision::inkling_grid), then decoded and preprocessed on the host
// (src/vision/inkling_image.h: transformers' Inkling2ImageProcessor), its tiles encoded by Inkling's vision tower on
// card 0 (runtime::vision::InklingTower). server::VisionIface keeps the features and holds the tower's lock around the
// encode only.
//
// The Image it returns has grid_t = 1 and the grid in IMAGE TOKENS (grid_h = rows, grid_w = cols), merge() is 1, and
// `features` is bf16 [rows * cols][2304]: one row per image token in raster order. The prompt holds rows * cols
// copies of pad_id() (the token `<|unused_200054|>`, `processor().image_token`) where the chat format wrote one.
// An image with more than --vision-max-pixels / (tile * tile) tokens is refused (400) from its header, not resized: the
// processor does not resize either.

#include <algorithm>
#include <cstdint>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/vision_side.h"
#include "model/inkling2.h"
#include "runtime/vision/inkling_tower.h"
#include "server/images.h"
#include "vision/inkling_image.h"

namespace cli {

class InklingVisionSide : public server::VisionIface {
 public:
  static vision::InklingProcessorConfig config(const std::string& snapshot) {
    return vision::inkling_processor_config(snapshot);
  }
  // the most image tokens an image may have: --vision-max-pixels worth of tiles, a tile being tile x tile pixels
  static uint32_t max_tokens(const vision::InklingProcessorConfig& c, uint32_t max_pixels) {
    if (max_pixels < c.tile * c.tile)
      throw std::runtime_error("--vision-max-pixels " + std::to_string(max_pixels) + " is below one image token's " +
                               std::to_string(c.tile) + " x " + std::to_string(c.tile) + " pixels; give at least that");
    return max_pixels / (c.tile * c.tile);
  }
  static uint32_t max_patches(const runtime::vision::InklingDesc& d, uint32_t tokens) {
    return tokens * d.merge * d.merge;
  }
  // check_tower_width for `snapshot`'s projector (vision_config.text_hidden_size) and Inkling 2 Mini's hidden size
  static void check_width(const std::string& flag, const std::string& snapshot) {
    check_tower_width(flag, runtime::vision::inkling_vision_desc(snapshot).text_hidden, model::Inkling2Desc::hidden);
  }
  // what the tower takes on its card (weights and scratch): the VRAM the planner keeps off device 0
  static size_t planned_bytes(const std::string& snapshot, uint32_t max_pixels) {
    const runtime::vision::InklingDesc d = runtime::vision::inkling_vision_desc(snapshot);
    return runtime::vision::weight_bytes(d) +
           runtime::vision::scratch_bytes(d, max_patches(d, max_tokens(config(snapshot), max_pixels)));
  }

  InklingVisionSide(l0::Context& ctx, const std::string& snapshot, uint32_t image_token_id, uint32_t max_pixels)
      : cfg_(config(snapshot)),
        desc_(runtime::vision::inkling_vision_desc(snapshot)),
        max_tokens_(max_tokens(cfg_, max_pixels)),
        tower_(ctx, snapshot, desc_, max_patches(desc_, max_tokens_)),
        pad_(image_token_id) {
    if (cfg_.tile != desc_.tile())
      throw std::runtime_error("processor_config.json's tile is " + std::to_string(cfg_.tile) +
                               " pixels, the tower's image token is " + std::to_string(desc_.tile()) + " (patch " +
                               std::to_string(desc_.patch) + " x merge " + std::to_string(desc_.merge) + ")");
  }

  uint32_t pad_id() const override { return pad_; }
  uint32_t merge() const override { return 1; }   // the grid is already in image tokens
  const vision::InklingProcessorConfig& processor() const { return cfg_; }
  size_t device_bytes() const { return tower_.device_bytes(); }

 protected:
  Header header(const std::string& url) override {
    const vision::ImageInfo info = vision::probe_image(vision::decode_data_url(url));
    const vision::InklingGrid g = vision::inkling_grid(info.height, info.width, cfg_, max_tokens_);
    // the preprocess holds the picture (3 bytes a pixel) and the tiles' bf16 values (6 bytes a tiled pixel)
    const uint64_t preprocess =
        3 * uint64_t(info.width) * info.height + 6 * uint64_t(g.tokens()) * cfg_.tile * cfg_.tile;
    return {uint32_t(g.tokens()), std::max(info.peak_bytes, preprocess + (1 << 20)), uint64_t(info.width) * info.height};
  }
  Decoded decode(const std::string& url) override {
    vision::Patches p = vision::preprocess_inkling(vision::decode_picture(vision::decode_data_url(url)), cfg_,
                                                   desc_.patch, max_tokens_);
    return {{p.grid_t, p.grid_h, p.grid_w, p.digest, nullptr}, std::move(p.bf16), {}};
  }
  std::vector<uint16_t> run(Decoded& d) override {
    const Image& im = d.image;
    std::vector<uint16_t> features(size_t(im.grid_h) * im.grid_w * desc_.text_hidden);
    tower_.encode(d.patches.data(), im.grid_t, im.grid_h, im.grid_w, features.data());
    std::print(stderr, "vision: an image of {:d} x {:d} tokens, encoded in {:.1f} ms\n", im.grid_h, im.grid_w,
               tower_.last_ms());
    return features;
  }

 private:
  vision::InklingProcessorConfig cfg_;
  runtime::vision::InklingDesc desc_;
  uint32_t max_tokens_;
  runtime::vision::InklingTower tower_;
  uint32_t pad_;
};

}  // namespace cli
