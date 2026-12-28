#pragma once
// The daemon's real encoder (docs/20-vision-sidecar.md): the Qwen family's vision tower
// (runtime/vision/vision_tower.h) and its host preprocess (vision/image.h), running in b70-visiond
// behind the same Encoder interface the stand-in does - the same code the text process would run
// in-process (src/cli/vision_side.h), so an image's patches, digest and feature rows are identical
// whichever process encoded them, and the prefix cache cannot tell them apart. The tower's weights
// and scratch live here; b70-serve loads neither.
#include <cstdint>
#include <memory>
#include <string>

#include "l0/context.h"
#include "vision/encoder.h"

namespace vision {

// `snapshot_dir`: the release whose model.visual.* tower and preprocessor_config.json to run, loaded
// onto `ctx`'s card before the socket opens. max/min_pixels bound every request the way the serve-side
// flags do (0: the checkpoint's own); the tower's scratch is sized for max_pixels, and a request may
// narrow the bounds but not widen them past what that scratch holds.
std::unique_ptr<Encoder> make_tower_encoder(l0::Context& ctx, const std::string& snapshot_dir, uint32_t max_pixels,
                                            uint32_t min_pixels);

}  // namespace vision
