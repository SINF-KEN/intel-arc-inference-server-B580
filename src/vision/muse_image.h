#pragma once
// Host-side image preprocessing for Muse Glimmer 1.5's vision tower (transformers' MuseGlimmerImageProcessor):
// aspect-ratio-preserving Lanczos-3 resize to a multiple of patch_size * merge_size (28) under a merged-token cap
// (max_image_tokens, 4096), rescale (1/255) and normalize ((x - mean) / std), then patchify in raster (grid_h, grid_w)
// order with each patch laid out (temporal_patch_size, channels, patch_size, patch_size) — 2 * 3 * 14 * 14 = 1176 bf16
// values per patch (the single frame duplicated across the two temporal slots).
#include <cstdint>
#include <string>
#include <utility>

#include "vision/image.h"

namespace vision {

struct MuseProcessorConfig {
  uint32_t patch_size = 14;
  uint32_t merge_size = 2;
  uint32_t temporal_patch_size = 2;
  uint32_t max_image_tokens = 4096;
  float rescale_factor = 1.0f / 255.0f;
  float mean[3] = {0.5f, 0.5f, 0.5f};
  float std[3] = {0.5f, 0.5f, 0.5f};
  uint32_t tile() const { return patch_size * merge_size; }
};

// Reads <snapshot_dir>/processor_config.json's image_processor block. Throws std::runtime_error on missing or
// unsupported fields.
MuseProcessorConfig muse_processor_config(const std::string& snapshot_dir);

// MuseGlimmerImageProcessor's smart_resize: the resize target (height, width) in pixels, each a multiple of `tile`, of
// the grid nearest the picture's aspect ratio with (height / tile) * (width / tile) <= max_tokens. Where two grids are
// equally near (a square between two tile counts) it is the one the processor takes: the first in the iteration order
// of its Python set (tests/vision/muse_image_test.cc holds the processor's answer for 10,592 sizes). A picture so long
// and thin that no grid of its floor and ceiling tile counts is within max_tokens gets the processor's nearest grid,
// which is over max_tokens.
std::pair<uint32_t, uint32_t> muse_smart_resize(uint32_t height, uint32_t width, uint32_t tile, uint32_t max_tokens);

// Patch grid {1, resized_h / patch_size, resized_w / patch_size} for a height x width image, capped by
// min(cfg.max_image_tokens, max_tokens). Throws std::invalid_argument, naming the size and the tokens, for a picture
// whose smart_resize grid is over the cap.
PatchGrid muse_patch_grid(uint32_t height, uint32_t width, const MuseProcessorConfig& cfg,
                          uint32_t max_tokens = 4096);

// Resizes (Lanczos-3, antialiased), rescales, normalizes and patchifies `image` into bf16
// [grid_h * grid_w][temporal_patch_size * 3 * patch_size * patch_size] in raster patch order. Throws as
// muse_patch_grid does, before anything is resized.
Patches preprocess_muse(const Image& image, const MuseProcessorConfig& cfg, uint32_t max_tokens = 4096);

}  // namespace vision
