// b70-visiond - the vision sidecar: an image-encoding process of its own, reachable over one Unix
// socket (docs/20-vision-sidecar.md). b70-serve holds no vision weights and never encodes: it asks
// this daemon, across the socket, for the feature rows a prompt splices in.
//
//   b70-visiond --socket PATH [--device N] [--model DIR] [--max-pixels N] [--min-pixels N] [--fake]
//
// With --model the daemon loads that release's vision tower and preprocesses and encodes exactly as
// b70-serve would in-process (vision_side.h): the same code, so the same patches, digests and
// features. Without it the daemon answers with the deterministic stand-in - the socket, the
// handshake and the request loop on a machine with no card (--fake) or no release named.
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>

#include "loader/snapshot.h"
#include "vision/daemon.h"
#include "vision/tower_encoder.h"

namespace {

void usage() {
  std::print(stderr,
             "usage: b70-visiond --socket PATH [--device N] [--model DIR] [--max-pixels N] [--min-pixels N] [--fake]\n"
             "  --socket PATH  the Unix socket b70-serve connects to (required)\n"
             "  --device N     the Level Zero GPU to hold, in this process's own view of the cards\n"
             "                 (default 0; independent of the text process's device, and of its\n"
             "                 ZE_AFFINITY_MASK: a launcher that starts both decides each one's cards)\n"
             "  --model DIR    the release whose vision tower to load (its model.visual.* weights and\n"
             "                 preprocessor_config.json): encodes answer with the real tower\n"
             "  --max-pixels N the largest image the tower's scratch is sized for - b70-serve's\n"
             "                 --vision-max-pixels, and the same value on both ends (default: the\n"
             "                 checkpoint's own)\n"
             "  --min-pixels N the smallest image scaled up to - b70-serve's --vision-min-pixels\n"
             "                 (default: the checkpoint's own)\n"
             "  --lifeline FD  the read end of a pipe the daemon ends with: b70-serve passes one to the daemon it\n"
             "                 starts, whose write end closes when the server ends, however it ends\n"
             "  --fake         no Level Zero at all: handshake and encodes answered by the stand-in\n");
}

}  // namespace

int main(int argc, char** argv) {
  vision::DaemonOptions o;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto need_value = [&](const std::string& flag) {
        if (i + 1 >= argc) throw std::runtime_error(flag + " needs a value");
        return argv[++i];
      };
      if (arg == "--help" || arg == "-h") {
        usage();
        return 0;
      } else if (arg == "--socket") {
        o.socket_path = need_value("--socket");
      } else if (arg == "--model") {
        o.model = need_value("--model");
      } else if (arg == "--max-pixels") {
        const std::string v = need_value("--max-pixels");
        uint32_t n = 0;
        const auto parsed = std::from_chars(v.data(), v.data() + v.size(), n);
        if (parsed.ec != std::errc() || parsed.ptr != v.data() + v.size())
          throw std::runtime_error("--max-pixels: not a number: " + v);
        o.max_pixels = n;
      } else if (arg == "--min-pixels") {
        const std::string v = need_value("--min-pixels");
        uint32_t n = 0;
        const auto parsed = std::from_chars(v.data(), v.data() + v.size(), n);
        if (parsed.ec != std::errc() || parsed.ptr != v.data() + v.size())
          throw std::runtime_error("--min-pixels: not a number: " + v);
        o.min_pixels = n;
      } else if (arg == "--device") {
        const std::string v = need_value("--device");
        uint32_t n = 0;
        const auto parsed = std::from_chars(v.data(), v.data() + v.size(), n);
        if (parsed.ec != std::errc() || parsed.ptr != v.data() + v.size())
          throw std::runtime_error("--device: not a number: " + v);  // from_chars: no throw, reports the reason
        o.device = n;
      } else if (arg == "--lifeline") {
        const std::string v = need_value("--lifeline");
        const auto parsed = std::from_chars(v.data(), v.data() + v.size(), o.lifeline);
        if (parsed.ec != std::errc() || parsed.ptr != v.data() + v.size() || o.lifeline < 0)
          throw std::runtime_error("--lifeline: not a file descriptor: " + v);
      } else if (arg == "--fake") {
        o.fake = true;
      } else {
        throw std::runtime_error("unknown flag " + arg);
      }
    }
    if (o.socket_path.empty()) throw std::runtime_error("--socket PATH is required (the socket b70-serve connects to)");
    if (o.fake && !o.model.empty())
      throw std::runtime_error("--fake answers with the stand-in encoder and never reads --model: drop one of the two");

    if (!o.fake && !o.model.empty()) {
      // The tower loaded here is the Qwen family's. Muse Glimmer 1.5's is another one, which b70-serve loads itself:
      // said before a card opens.
      std::string dir = o.model;   // a directory, or a repo id of the Hugging Face cache
      try {
        dir = loader::resolve_snapshot(o.model);
      } catch (const std::exception&) {   // the tower's load names what is wrong with it
      }
      const std::string config = (std::filesystem::path(dir) / "config.json").string();
      if (std::filesystem::exists(config) && loader::model_type_of(loader::read_json(config)) == "muse_glimmer")
        throw std::runtime_error("--model " + o.model + ": the sidecar serves the Qwen family's tower; Muse Glimmer "
                                 "1.5's vision tower loads in b70-serve itself (--vision on, no --vision-sidecar)");
      const std::string model = o.model;
      const uint32_t max_pixels = o.max_pixels, min_pixels = o.min_pixels;
      o.make_encoder = [model, max_pixels, min_pixels](l0::Context& ctx) {
        return vision::make_tower_encoder(ctx, model, max_pixels, min_pixels);
      };
    }
    vision::VisionDaemon d(std::move(o));
    d.open();
    std::print(stderr, "{}\n", d.describe());
    d.run();
  } catch (const std::exception& e) {
    std::print(stderr, "b70-visiond: {}\n", e.what());
    return 1;
  }
  return 0;
}
