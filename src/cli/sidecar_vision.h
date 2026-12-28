#pragma once
// b70-serve's vision side (server::VisionIface) for the Qwen family when the tower sits in the
// sidecar: an image part's data URL comes off its base64 here and the bytes cross the socket
// (vision::SidecarClient, docs/20-vision-sidecar.md); the daemon's answer is the feature rows. The
// preprocess, the tower and the daemon's own feature cache are the daemon's - and they are the
// same code and the same digest (the grid and the patches, vision/image.h) the in-process side
// runs (vision_side.h), so a prefix-cache entry written by either backend is a hit for the other.
// This process loads no vision weights: a daemon that is not there fails image requests and text
// serving does not notice.
//
// server::VisionIface splits an encode into header(), decode() and run(); the daemon answers all
// three with one encode call, so the split lives here: header() reads the image's own header
// through vision::probe_image and sizes it with the shared vision::patch_grid - the same two
// calls the in-process side's header() makes, from the same ProcessorConfig, so its token count
// is the same number. decode() sends the bytes and puts the returned rows in Decoded::features;
// run() moves them to the base, which owns the tracked allocation. Nothing is ever re-sent: an
// image the base kept comes back from its own cache and none of the three steps runs.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/vision_side.h"   // VisionSide::max_patches and config, the sizing header() shares
#include "server/images.h"
#include "vision/sidecar.h"
#include "vision/image.h"

namespace cli {

// The capabilities a real tower for `snapshot` must advertise with the effective processor bounds `cfg`.
inline vision::Capabilities expected_sidecar_capabilities(const std::string& snapshot,
                                                           const vision::ProcessorConfig& cfg) {
  vision::Capabilities c;
  c.name = "qwen-vit";
  c.hidden = tower_desc_for_processor(snapshot, cfg).out_hidden;
  c.merge = cfg.merge;
  c.max_tokens = VisionSide::max_patches(cfg) / (cfg.merge * cfg.merge);
  c.patch = cfg.patch;
  c.temporal_patch = cfg.temporal_patch;
  c.model_id = vision::snapshot_identity(snapshot);
  c.processor_id = vision::processor_identity(cfg);
  return c;
}

// Refuse a pairing before any image is encoded. The identity fields, which the protocol leaves optional
// for the stand-in, are required of a real --vision sidecar.
inline void check_sidecar_handshake(const vision::Handshake& actual, const vision::Capabilities& expected,
                                    const std::string& socket) {
  auto refuse = [&](const std::string& why) {
    throw std::runtime_error("--vision-sidecar: the daemon on " + socket + " " + why);
  };
  if (actual.protocol != vision::kProtocol)
    refuse("speaks protocol " + std::to_string(actual.protocol) + " instead of " + std::to_string(vision::kProtocol));
  if (actual.encoder.name == "fake")
    refuse("answers with the stand-in encoder: start it with --model the release whose tower to load (or let "
           "--vision-sidecar on start it beside this server)");
  if (actual.encoder.name != expected.name)
    refuse("answers with encoder '" + actual.encoder.name + "' instead of '" + expected.name + "'");
  if (actual.encoder.patch == 0 || actual.encoder.temporal_patch == 0 || actual.encoder.model_id.empty() ||
      actual.encoder.processor_id.empty())
    refuse("does not advertise complete model/processor identity; restart it with the current b70-visiond");
  if (actual.encoder.hidden != expected.hidden)
    refuse("writes image rows " + std::to_string(actual.encoder.hidden) + " wide; expected " +
           std::to_string(expected.hidden));
  if (actual.encoder.merge != expected.merge)
    refuse("merges patches " + std::to_string(actual.encoder.merge) + " by " + std::to_string(actual.encoder.merge) +
           "; expected " + std::to_string(expected.merge) + " by " + std::to_string(expected.merge));
  if (actual.encoder.patch != expected.patch)
    refuse("uses patch size " + std::to_string(actual.encoder.patch) + "; expected " + std::to_string(expected.patch));
  if (actual.encoder.temporal_patch != expected.temporal_patch)
    refuse("uses temporal patch size " + std::to_string(actual.encoder.temporal_patch) + "; expected " +
           std::to_string(expected.temporal_patch));
  if (actual.encoder.max_tokens != expected.max_tokens)
    refuse("caps an image at " + std::to_string(actual.encoder.max_tokens) + " tokens; expected " +
           std::to_string(expected.max_tokens));
  if (actual.encoder.model_id != expected.model_id)
    refuse("loaded a different model snapshot");
  if (actual.encoder.processor_id != expected.processor_id)
    refuse("uses a different image processor or pixel bounds");
}

class SidecarVisionSide : public server::VisionIface {
 public:
  // `sidecar`: the greeted sidecar whose handshake the caller has checked against the served model
  // (its encoder is a tower of the snapshot's width and merge side, not the stand-in).
  // `cfg`: the served snapshot's processor config with the --vision-max/min-pixels bounds
  // applied (VisionSide::config) - header() sizes images with it exactly as the in-process side
  // does, and decode() forwards its bounds to every daemon encode.
  // The chat client sends the whole history every turn: the base64 comes off here, and the encode
  // replays from the daemon's feature cache - a local socket round trip is all an image seen costs.
  SidecarVisionSide(vision::Sidecar& sidecar, uint32_t image_token_id, vision::ProcessorConfig cfg,
                    const vision::Handshake& expected)
      : sidecar_(sidecar), pad_(image_token_id), cfg_(cfg), expected_(expected) {}

  uint32_t pad_id() const override { return pad_; }
  uint32_t merge() const override { return cfg_.merge; }

 protected:
  // The image's tokens, the host memory its decode holds (in the daemon here) and its pixels, from
  // its header alone - vision::probe_image and vision::patch_grid, the in-process side's own two
  // calls; the refusal and its words are theirs too, so a too-large image is refused identically
  // with or without a daemon.
  Header header(const std::string& url) override {
    const vision::ImageInfo info = vision::probe_image(vision::decode_data_url(url));
    const vision::PatchGrid g = vision::patch_grid(info.height, info.width, cfg_);
    if (uint64_t(g.t) * g.h * g.w > VisionSide::max_patches(cfg_))
      throw std::invalid_argument("the image is sized to " + std::to_string(g.h * cfg_.patch) + " x " +
                                  std::to_string(g.w * cfg_.patch) + " pixels, over --vision-max-pixels " +
                                  std::to_string(cfg_.max_pixels) + ": send a smaller image or lower " +
                                  "--vision-min-pixels");
    return {g.tokens(cfg_.merge),
            std::max(info.peak_bytes, vision::preprocess_peak_bytes(info.height, info.width, cfg_)),
            uint64_t(info.width) * info.height};
  }
  // One daemon encode end to end: preprocess, tower, rows. The daemon's refusal (a bad image,
  // bounds it will not encode) arrives as SidecarRefused - the daemon's words, an
  // invalid_argument, the request's 400 like the in-process side's refusals. The times are the
  // daemon's: this call also waits for the daemon's encoder and runs the tower, and only the decode
  // counts against the request's decode limit.
  Decoded decode(const std::string& url) override {
    // The request that observed the broken stream still fails. The next image request reconnects once,
    // and the replacement handshake must retain the protocol and encoder identity accepted at startup.
    sidecar_.ensure_connected(expected_);
    vision::EncodeResult r = sidecar_.client().encode(vision::decode_data_url(url), cfg_.min_pixels, cfg_.max_pixels);
    return {{r.grid_t, r.grid_h, r.grid_w, r.digest, nullptr, r.decode_s, r.tower_s}, {}, std::move(r.features), true};
  }
  std::vector<uint16_t> run(Decoded& d) override { return std::move(d.features); }

 private:
  vision::Sidecar& sidecar_;
  uint32_t pad_;
  vision::ProcessorConfig cfg_;
  vision::Handshake expected_;
};

}  // namespace cli
