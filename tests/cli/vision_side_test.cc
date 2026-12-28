// cli::VisionSide's host side for the Qwen towers' image processor: the smallest and largest image it is given
// (--vision-min-pixels / --vision-max-pixels) and its refusals, the prefix cache's disk namespace part that names the
// tower and the sizes, and the refusal of a tower whose rows are not the served model's width (cli::InklingVisionSide's
// too); and cli::SidecarVisionSide over a daemon with the stand-in encoder: what a header gives and whose times an image
// has. The processor's own numbers are image_test's. Usage: vision_side_test <fixtures dir with
// preprocessor_config.json>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>

#include "check.h"
#include "cli/inkling_vision_side.h"
#include "cli/sidecar_vision.h"
#include "cli/vision_side.h"
#include "vision/daemon.h"

namespace {

using cli::VisionSide;

std::string refusal(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

void expect_refusal(const std::function<void()>& fn, const char* mentions) {
  const std::string what = refusal(fn);
  if (what.find(mentions) == std::string::npos) {
    std::fprintf(stderr, "expected a refusal mentioning \"%s\", got \"%s\"\n", mentions, what.c_str());
    std::exit(1);
  }
}

std::string data_url(const std::string& b) {
  static const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string s = "data:image/png;base64,";
  const auto at = [&](size_t i) { return i < b.size() ? uint32_t(uint8_t(b[i])) : 0u; };
  for (size_t i = 0; i < b.size(); i += 3) {
    const uint32_t v = at(i) << 16 | at(i + 1) << 8 | at(i + 2);
    s += a[v >> 18];
    s += a[v >> 12 & 63];
    s += i + 1 < b.size() ? a[v >> 6 & 63] : '=';
    s += i + 2 < b.size() ? a[v & 63] : '=';
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 2);
  const std::string dir = argv[1];
  constexpr uint32_t kMax = 4194304;

  // no flag: the checkpoint's own smallest image (65,536), the largest lowered to --vision-max-pixels
  vision::ProcessorConfig c = VisionSide::config(dir, kMax);
  CHECK(c.min_pixels == 65536 && c.max_pixels == kMax);
  CHECK(VisionSide::config(dir, 1048576).max_pixels == 1048576);
  // --vision-min-pixels: the smallest image; the largest and the tower's patches stay what --vision-max-pixels says
  c = VisionSide::config(dir, kMax, 524288);
  CHECK(c.min_pixels == 524288 && c.max_pixels == kMax);
  CHECK(VisionSide::max_patches(c) == VisionSide::max_patches(VisionSide::config(dir, kMax)));
  CHECK(VisionSide::config(dir, kMax, 1024).min_pixels == 1024);   // one image token: lower than the checkpoint's is taken
  CHECK(VisionSide::config(dir, 524288, 524288).min_pixels == 524288);
  CHECK(VisionSide::config(dir, 524288, 524288).max_pixels == 524288);
  expect_refusal([&] { VisionSide::config(dir, kMax, 1000); }, "--vision-min-pixels 1000 is below one image token's 1024");
  expect_refusal([&] { VisionSide::config(dir, kMax, 4194305); },
                 "--vision-min-pixels 4194305 is above the largest image, 4194304 pixels; lower it or raise "
                 "--vision-max-pixels");
  expect_refusal([&] { VisionSide::config(dir, 65535); }, "--vision-max-pixels 65535 is below the image processor's");
  expect_refusal([&] { VisionSide::config(dir, 0); }, "--vision-max-pixels 0 is below the image processor's");
  expect_refusal([&] { VisionSide::config(dir, 65535, 70000); }, "--vision-min-pixels 70000 is above the largest image");

  // the disk namespace's part: the tower and the sizes the processor runs at
  const std::string base = VisionSide::cache_identity(dir, kMax, 0);
  CHECK(base == VisionSide::cache_identity(dir, kMax, 0));
  CHECK(base.find("pixels 65536-4194304") != std::string::npos);
  CHECK(base != VisionSide::cache_identity(dir, kMax, 524288));
  CHECK(VisionSide::cache_identity(dir, kMax, 524288).find("pixels 524288-4194304") != std::string::npos);
  CHECK(base != VisionSide::cache_identity(dir, 2097152, 0));
  const std::filesystem::path other =
      std::filesystem::temp_directory_path() / ("vision_side_test_tower_" + std::to_string(::getpid()));
  std::filesystem::create_directories(other);
  std::filesystem::copy_file(dir + "/preprocessor_config.json", other / "preprocessor_config.json",
                             std::filesystem::copy_options::overwrite_existing);
  CHECK(base != VisionSide::cache_identity(other.string(), kMax, 0));
  // and the tower's files: the same directory with a file rewritten (here one byte longer) is another tower
  const std::string before_edit = VisionSide::cache_identity(other.string(), kMax, 0);
  std::ofstream(other / "preprocessor_config.json", std::ios::app) << "\n";
  CHECK(before_edit != VisionSide::cache_identity(other.string(), kMax, 0));
  std::filesystem::remove_all(other);

  // the tower's width against the served model's hidden size (Qwen: text_config or the top level; Inkling 2 Mini: its
  // 2,304), refused before the device
  const std::filesystem::path widths =
      std::filesystem::temp_directory_path() / ("vision_side_test_widths_" + std::to_string(::getpid()));
  const auto write = [&](const char* name, const std::string& config) {
    std::filesystem::create_directories(widths / name);
    std::ofstream(widths / name / "config.json") << config;
    return (widths / name).string() + "/";
  };
  const std::string tower = write("tower", "{\"vision_config\": {\"out_hidden_size\": 2048}}");
  VisionSide::check_width("--vision on", tower, write("q4", "{\"text_config\": {\"hidden_size\": 2048}}"));
  VisionSide::check_width("--vision P", tower, write("text_only", "{\"hidden_size\": 2048}"));
  const std::string q38 = write("q38", "{\"text_config\": {\"hidden_size\": 5120}}");
  expect_refusal([&] { VisionSide::check_width("--vision P", tower, q38); },
                 "--vision P: its vision tower writes image rows 2048 wide, and the served model's hidden size is "
                 "5120; give --vision the served model's own release");
  expect_refusal([&] { VisionSide::check_width("--vision P", tower, write("none", "{\"text_config\": {}}")); },
                 "config.json gives no hidden_size");
  const std::string inkling = "{\"model_type\": \"inkling2_loop\", \"vision_config\": "
                              "{\"model_type\": \"inkling2_vision\", \"text_hidden_size\": ";
  cli::InklingVisionSide::check_width("--vision on", write("inkling", inkling + "2304}}"));
  expect_refusal([&] { cli::InklingVisionSide::check_width("--vision P", write("inkling_wide", inkling + "4608}}")); },
                 "--vision P: its vision tower writes image rows 4608 wide, and the served model's hidden size is "
                 "2304");
  std::filesystem::remove_all(widths);

  // The sidecar handshake must name the complete tower and processor, not just compatible row widths.
  vision::Capabilities expected;
  expected.name = "qwen-vit";
  expected.hidden = 2048;
  expected.merge = 2;
  expected.max_tokens = 4096;
  expected.patch = 16;
  expected.temporal_patch = 2;
  expected.model_id = "model-a";
  expected.processor_id = "processor-a";
  vision::Handshake actual;
  actual.protocol = vision::kProtocol;
  actual.encoder = expected;
  cli::check_sidecar_handshake(actual, expected, "test.sock");
  auto different = [&](const char* field, const char* mentions) {
    actual.encoder = expected;
    if (std::string(field) == "name") actual.encoder.name = "other-tower";
    if (std::string(field) == "hidden") actual.encoder.hidden = 1024;
    if (std::string(field) == "merge") actual.encoder.merge = 4;
    if (std::string(field) == "patch") actual.encoder.patch = 8;
    if (std::string(field) == "temporal_patch") actual.encoder.temporal_patch = 4;
    if (std::string(field) == "max_tokens") actual.encoder.max_tokens = 2048;
    if (std::string(field) == "model_id") actual.encoder.model_id = "model-b";
    if (std::string(field) == "processor_id") actual.encoder.processor_id = "processor-b";
    expect_refusal([&] { cli::check_sidecar_handshake(actual, expected, "test.sock"); }, mentions);
  };
  different("name", "instead of 'qwen-vit'");
  different("hidden", "writes image rows 1024 wide");
  different("merge", "merges patches 4 by 4");
  different("patch", "uses patch size 8");
  different("temporal_patch", "uses temporal patch size 4");
  different("max_tokens", "caps an image at 2048 tokens");
  different("model_id", "loaded a different model snapshot");
  different("processor_id", "uses a different image processor or pixel bounds");
  actual.encoder = expected;
  actual.encoder.model_id.clear();
  expect_refusal([&] { cli::check_sidecar_handshake(actual, expected, "test.sock"); },
                 "does not advertise complete model/processor identity");
  actual.encoder = expected;
  actual.encoder.name = "fake";
  expect_refusal([&] { cli::check_sidecar_handshake(actual, expected, "test.sock"); }, "stand-in encoder");
  actual.encoder = expected;
  actual.protocol = vision::kProtocol + 1;
  expect_refusal([&] { cli::check_sidecar_handshake(actual, expected, "test.sock"); }, "speaks protocol 2");

  // The sidecar's side of server::VisionIface over a daemon with the stand-in encoder, in this process
  {
    vision::DaemonOptions options;
    options.socket_path = "/tmp/vision_side_test_" + std::to_string(::getpid()) + ".sock";
    options.fake = true;
    auto* const daemon = new vision::VisionDaemon(options);   // run() does not return: it lives as long as the process
    daemon->open();
    std::thread([daemon] { daemon->run(); }).detach();
    vision::Sidecar sidecar =
        vision::Sidecar::open({.socket = options.socket_path, .device = {}, .binary = {}, .extra_args = {}});
    ::unlink(options.socket_path.c_str());
    const vision::ProcessorConfig cfg = VisionSide::config(dir, kMax);
    cli::SidecarVisionSide side(sidecar, 1, cfg, sidecar.handshake());

    // an image's header gives its tokens, the host memory of its decode and its pixels (the 400 MP limit of a request)
    std::ifstream in(dir + "/rgb_512x208_min_524288.png", std::ios::binary);
    const std::string png((std::istreambuf_iterator<char>(in)), {});
    CHECK(!png.empty());
    const server::VisionIface::Probe picture = side.probe(data_url(png));
    CHECK(picture.pixels == 512u * 208u);
    CHECK(picture.tokens == vision::patch_grid(208, 512, cfg).tokens(cfg.merge));
    CHECK(picture.bytes >= vision::preprocess_peak_bytes(208, 512, cfg));

    // an image's times are the daemon's own: the decode does not count the tower's run or the wait for the encoder
    const auto never = [] { return false; };
    server::VisionIface::Probe probe;
    probe.key.fill(7);
    probe.bytes = 1;
    const server::VisionIface::Image slow = side.encode(data_url("fake:slow"), probe, never);
    CHECK(slow.decode_s == vision::kFakeDecodeSeconds && slow.tower_s == vision::kFakeSlowSeconds);
    // and 0 when nothing ran: the features kept here, and a hit in the daemon's cache
    const server::VisionIface::Image kept = side.encode(data_url("fake:slow"), probe, never);
    CHECK(kept.decode_s == 0 && kept.tower_s == 0);
    probe.key.fill(8);
    const server::VisionIface::Image hit = side.encode(data_url("fake:slow"), probe, never);
    CHECK(hit.decode_s == 0 && hit.tower_s == 0);
  }
  std::printf("vision_side_test: ok\n");
  return 0;
}
