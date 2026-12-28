// Host-side image input (src/vision/image.h) against transformers 5.26's Qwen2VLImageProcessor, from the fixtures
// tools/oracle/qwen4_image_fixtures.py wrote: smart_resize on a sweep of sizes, every fixture decoded and preprocessed
// (bit-exact for everything but JPEG pixels, which stb_image decodes within a few levels of libjpeg-turbo; a 16-bit
// gray PNG's picture is the engine's high-byte one, not PIL's clipped one), the digest, the data URL parser, the
// decoder's refusals, the header probe and the refusal of a buffer that cannot be allocated. Host only.
//   image_test <tests/vision/fixtures>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <utility>

#include <sys/resource.h>
#include <unistd.h>

#include "check.h"
#include "common/bf16.h"
#include "common/json.h"
#include "server/sha256.h"
#include "vision/image.h"
#include "vision/inkling_image.h"

namespace {

std::string g_dir;

std::vector<uint8_t> read_file(const std::string& name) {
  std::ifstream in(g_dir + "/" + name, std::ios::binary);
  CHECK(in.good());
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in.good());
  return std::string(std::istreambuf_iterator<char>(in), {});
}

std::string hex(const uint8_t* p, size_t n) {
  std::string s;
  char b[3];
  for (size_t i = 0; i < n; ++i) {
    std::snprintf(b, sizeof b, "%02x", p[i]);
    s += b;
  }
  return s;
}
std::string sha_hex(const void* data, size_t len) {
  const auto d = server::sha256(data, len);
  return hex(d.data(), d.size());
}

// The body of std::invalid_argument thrown by fn, or "" when it did not throw (anything else fails the test).
std::string refusal(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::invalid_argument& e) {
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

// ---------------------------------------------------------------- smart_resize

void smart_resize_sweep() {
  std::ifstream in(g_dir + "/smart_resize.csv");
  CHECK(in.good());
  std::string line;
  size_t rows = 0, errors = 0;
  while (std::getline(in, line)) {
    std::istringstream is(line);
    uint32_t h, w, factor, mn, mx;
    std::string arrow;
    is >> h >> w >> factor >> mn >> mx >> arrow;
    CHECK(arrow == "->");
    std::string next;
    is >> next;
    if (next == "error") {
      CHECK(!refusal([&] { vision::smart_resize(h, w, factor, mn, mx); }).empty());
      ++errors;
    } else {
      const uint32_t eh = uint32_t(std::stoul(next));
      uint32_t ew;
      is >> ew;
      const auto [rh, rw] = vision::smart_resize(h, w, factor, mn, mx);
      if (rh != eh || rw != ew) {
        std::fprintf(stderr, "smart_resize(%u, %u, %u, %u, %u) = %u x %u, transformers gives %u x %u\n", h, w, factor, mn,
                     mx, rh, rw, eh, ew);
        std::exit(1);
      }
    }
    ++rows;
  }
  CHECK(rows > 3000 && errors > 0);
  std::printf("smart_resize: %zu sizes match transformers (%zu aspect-ratio refusals)\n", rows, errors);
}

// --vision-min-pixels 524288 (vLLM's mm-processor-kwargs min_pixels): a 512 x 208 picture goes from 96 image tokens at the
// checkpoint's 65,536 to 540, a 1,920 x 1,080 one is above the minimum and stays at 2,040 (transformers' numbers).
void min_pixels_cases() {
  const auto size = [](uint32_t h, uint32_t w, uint32_t mn) { return vision::smart_resize(h, w, 32, mn, 4194304); };
  CHECK(size(208, 512, 65536) == std::make_pair(192u, 512u));
  CHECK(size(208, 512, 524288) == std::make_pair(480u, 1152u));
  CHECK(size(600, 800, 524288) == std::make_pair(640u, 864u));
  CHECK(size(1080, 1920, 524288) == std::make_pair(1088u, 1920u));
  // the prefix cache keys an image's tokens by the digest of these patches: another minimum is another key
  const vision::Image im = vision::decode_image(read_file("rgb_512x208_min_524288.png"));
  vision::ProcessorConfig cfg = vision::processor_config(g_dir);
  cfg.max_pixels = 4194304;
  const vision::Patches small = vision::preprocess(im, cfg), again = vision::preprocess(im, cfg);
  cfg.min_pixels = 524288;
  const vision::Patches big = vision::preprocess(im, cfg);
  CHECK(small.tokens(2) == 96 && big.tokens(2) == 540);
  CHECK(small.digest == again.digest && small.digest != big.digest);
  std::printf("min_pixels 524288: 512 x 208 -> 540 tokens (96 at 65,536) as transformers gives, another digest\n");
}

// ---------------------------------------------------------------- processor_config

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream(path, std::ios::binary) << text;
}

void processor_config_cases() {
  const auto cfg = vision::processor_config(g_dir);
  CHECK(cfg.min_pixels == 65536 && cfg.max_pixels == 16777216);
  CHECK(cfg.patch == 16 && cfg.temporal_patch == 2 && cfg.merge == 2);
  for (int c = 0; c < 3; ++c) CHECK(cfg.mean[c] == 0.5f && cfg.std[c] == 0.5f);

  const auto dir = std::filesystem::temp_directory_path() / "b70_image_test_config";
  std::filesystem::create_directories(dir);
  const std::string good = read_text(g_dir + "/preprocessor_config.json");
  auto expect_error = [&](const std::string& text, const char* mentions) {
    write_text(dir / "preprocessor_config.json", text);
    try {
      vision::processor_config(dir.string());
    } catch (const std::runtime_error& e) {
      CHECK(std::string(e.what()).find(mentions) != std::string::npos);
      return;
    }
    std::fprintf(stderr, "processor_config accepted a config with a bad %s\n", mentions);
    std::exit(1);
  };
  auto replaced = [&](const std::string& from, const std::string& to) {
    std::string t = good;
    const size_t at = t.find(from);
    CHECK(at != std::string::npos);
    return t.replace(at, from.size(), to);
  };
  std::filesystem::remove(dir / "preprocessor_config.json");
  try {
    vision::processor_config(dir.string());
    CHECK(false);
  } catch (const std::runtime_error& e) {
    CHECK(std::string(e.what()).find("preprocessor_config.json") != std::string::npos);
  }
  expect_error(replaced("Qwen2VLImageProcessorFast", "Qwen3VLImageProcessor"), "image_processor_type");
  expect_error(replaced("\"merge_size\"", "\"merge_sizes\""), "merge_size");
  expect_error(replaced("\"shortest_edge\"", "\"shortest\""), "shortest_edge");
  expect_error(replaced("\"patch_size\": 16", "\"patch_size\": 16.5"), "patch_size");
  expect_error(replaced("\"image_std\": [\n        0.5,", "\"image_std\": [\n        0.0,"), "image_std");
  expect_error(replaced("\"merge_size\": 2,", "\"merge_size\": 2, \"do_normalize\": false,"), "do_normalize");
  expect_error(replaced("\"merge_size\": 2,", "\"merge_size\": 2, \"resample\": 2,"), "resample");
  std::filesystem::remove_all(dir);

  // The tower and processor must agree on the geometry before either path allocates a grid. These are host-only
  // checks: no card or weight file is needed to refuse a mismatched snapshot pair.
  vision::check_tower_processor_compatibility(16, 2, 2, cfg);
  auto bad_cfg = cfg;
  bad_cfg.patch = 8;
  expect_refusal([&] { vision::check_tower_processor_compatibility(16, 2, 2, bad_cfg); }, "disagree");
  bad_cfg = cfg;
  bad_cfg.temporal_patch = 4;
  expect_refusal([&] { vision::check_tower_processor_compatibility(16, 2, 2, bad_cfg); }, "disagree");
  bad_cfg = cfg;
  bad_cfg.merge = 4;
  expect_refusal([&] { vision::check_tower_processor_compatibility(16, 2, 2, bad_cfg); }, "disagree");
}

void identity_cases() {
  const auto root = std::filesystem::temp_directory_path() / "b70_image_test_identity";
  std::filesystem::remove_all(root);
  const auto a = root / "a", b = root / "b";
  std::filesystem::create_directories(a);
  std::filesystem::create_directories(b);
  const std::string config = R"({"vision_config":{"out_hidden_size":2048}})";
  const std::string index = R"({"weight_map":{}})";
  for (const auto* dir : {&a, &b}) {
    write_text(*dir / "config.json", config);
    write_text(*dir / "model.safetensors.index.json", index);
  }
  const std::string id = vision::snapshot_identity(a.string());
  CHECK(id.size() == 64);
  CHECK(id == vision::snapshot_identity(b.string()));  // the same export at another path is the same model
  write_text(a / "config.json", config + "\n");
  CHECK(id != vision::snapshot_identity(a.string()));
  write_text(a / "config.json", config);
  write_text(a / "model.safetensors.index.json", index + "\n");
  CHECK(id != vision::snapshot_identity(a.string()));
  std::filesystem::remove_all(root / "empty");
  CHECK(vision::snapshot_identity((root / "empty").string()).empty());

  const auto cfg = vision::processor_config(g_dir);
  const std::string processor = vision::processor_identity(cfg);
  auto changed = cfg;
  changed.max_pixels += 1;
  CHECK(processor != vision::processor_identity(changed));
  changed = cfg;
  changed.mean[0] = 0.25f;
  CHECK(processor != vision::processor_identity(changed));
  std::filesystem::remove_all(root);
}

// ---------------------------------------------------------------- data URLs

std::string base64(const std::vector<uint8_t>& b) {
  static const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string s;
  for (size_t i = 0; i < b.size(); i += 3) {
    const uint32_t v = uint32_t(b[i]) << 16 | (i + 1 < b.size() ? uint32_t(b[i + 1]) << 8 : 0) | (i + 2 < b.size() ? b[i + 2] : 0);
    s += a[v >> 18];
    s += a[v >> 12 & 63];
    s += i + 1 < b.size() ? a[v >> 6 & 63] : '=';
    s += i + 2 < b.size() ? a[v & 63] : '=';
  }
  return s;
}

void data_url_cases() {
  const std::vector<uint8_t> png = read_file("rgb_noise.png");
  const std::string b64 = base64(png);
  CHECK(vision::decode_data_url("data:image/png;base64," + b64) == png);
  CHECK(vision::decode_data_url("data:image/jpeg;base64," + b64) == png);  // the media type is not checked against the bytes
  CHECK(vision::decode_data_url(b64) == png);                              // bare base64
  CHECK(vision::decode_data_url("data:image/png;charset=x;base64," + b64) == png);
  // white space and line breaks inside the payload are skipped, as base64.decodebytes skips them
  std::string wrapped;
  for (size_t i = 0; i < b64.size(); i += 76) wrapped += b64.substr(i, 76) + "\r\n";
  CHECK(vision::decode_data_url("data:image/png;base64," + wrapped) == png);
  // missing padding is accepted; what follows a second comma is ignored
  std::string unpadded = b64;
  while (!unpadded.empty() && unpadded.back() == '=') unpadded.pop_back();
  CHECK(vision::decode_data_url(unpadded) == png);
  CHECK(vision::decode_data_url("data:image/png;base64," + b64 + ",trailing") == png);
  CHECK((vision::decode_data_url("QQ==") == std::vector<uint8_t>{'A'}));
  CHECK((vision::decode_data_url("QUI=") == std::vector<uint8_t>{'A', 'B'}));
  CHECK((vision::decode_data_url("QUJD") == std::vector<uint8_t>{'A', 'B', 'C'}));
  // a pad that completes a group ends the payload, as base64.decodebytes stops there; a pad that does not is skipped
  CHECK((vision::decode_data_url("QQ==QUJD") == std::vector<uint8_t>{'A'}));
  CHECK((vision::decode_data_url("QUI=QUJD") == std::vector<uint8_t>{'A', 'B'}));
  CHECK((vision::decode_data_url("QUJDQQ=\n=QUJD") == std::vector<uint8_t>{'A', 'B', 'C', 'A'}));
  CHECK((vision::decode_data_url("=QUJD") == std::vector<uint8_t>{'A', 'B', 'C'}));
  CHECK(b64.ends_with("=="));   // rgb_noise.png's 10,618 bytes: what follows its padding is not read
  CHECK(vision::decode_data_url("data:image/png;base64," + b64 + "QUJD") == png);

  expect_refusal([] { vision::decode_data_url("data:text/plain;base64,QUJD"); }, "data:image/");
  expect_refusal([] { vision::decode_data_url("data:application/octet-stream;base64,QUJD"); }, "data:image/");
  expect_refusal([] { vision::decode_data_url("data:image/png;base64"); }, "no comma");
  expect_refusal([] { vision::decode_data_url("data:image/png,QUJD"); }, "base64");
  expect_refusal([] { vision::decode_data_url("data:image/png;base64,"); }, "empty");
  expect_refusal([] { vision::decode_data_url(""); }, "empty");
  expect_refusal([] { vision::decode_data_url("data:image/png;base64,QUJDR"); }, "truncated");
  expect_refusal([] { vision::decode_data_url("data:image/png;base64,!!!!"); }, "empty");
  expect_refusal([] { vision::decode_data_url("https://example.com/cat.png"); }, "not fetched");
  // the scheme in any case: refused as a URL, not decoded as base64 into an unrecognised format
  expect_refusal([] { vision::decode_data_url("HTTP://example.com/cat.png"); }, "not fetched");
  expect_refusal([] { vision::decode_data_url("Https://example.com/cat.png"); }, "not fetched");
  // the refusal's quote of the URL (24 bytes) ends before a character, not inside one: "data:" and nine of ten "é"
  std::string accents = "data:";
  for (int i = 0; i < 10; ++i) accents += "\xc3\xa9";
  expect_refusal([&] { vision::decode_data_url(accents); }, ("(got \"" + accents.substr(0, 23) + "\")").c_str());
  std::printf("data URLs: accept and refuse cases pass\n");
}

// ---------------------------------------------------------------- fixtures

struct Tally {
  int jpeg_decode_max = 0;     // largest |stb - PIL| RGB level over the JPEG fixtures
  float jpeg_patch_max = 0;    // largest |stb - PIL| bf16-value difference of the end-to-end patches
  int images = 0, exact = 0, jpeg = 0, refused = 0;
};

vision::ProcessorConfig fixture_config(const common::json::Value& entry) {
  vision::ProcessorConfig cfg = vision::processor_config(g_dir);
  cfg.min_pixels = uint32_t(entry.at("config").at("min_pixels").num());
  cfg.max_pixels = uint32_t(entry.at("config").at("max_pixels").num());
  return cfg;
}

void check_patches(const std::string& name, const vision::Patches& got, const common::json::Value& entry) {
  const auto& grid = entry.at("grid_thw").arr();
  CHECK(got.grid_t == grid[0].num() && got.grid_h == grid[1].num() && got.grid_w == grid[2].num());
  CHECK(got.tokens(2) == entry.at("tokens").num());
  CHECK(got.bf16.size() == size_t(got.grid_t) * got.grid_h * got.grid_w * 1536);
  if (const auto* f = entry.find("bf16_file")) {
    const auto want = read_file(f->str());
    CHECK(want.size() == got.bf16.size() * 2);
    if (std::memcmp(want.data(), got.bf16.data(), want.size()) != 0) {
      for (size_t i = 0; i < got.bf16.size(); ++i)
        if (uint16_t(want[2 * i] | want[2 * i + 1] << 8) != got.bf16[i]) {
          std::fprintf(stderr, "%s: patch %zu element %zu is %04x, transformers gives %04x\n", name.c_str(), i / 1536, i % 1536,
                       got.bf16[i], want[2 * i] | want[2 * i + 1] << 8);
          break;
        }
      std::exit(1);
    }
  } else {
    const auto want = read_file(entry.at("rows_file").str());
    const auto& rows = entry.at("rows").arr();
    CHECK(want.size() == rows.size() * 1536 * 2);
    for (size_t k = 0; k < rows.size(); ++k)
      CHECK(std::memcmp(&want[k * 3072], &got.bf16[size_t(rows[k].num()) * 1536], 3072) == 0);
  }
  CHECK(sha_hex(got.bf16.data(), got.bf16.size() * 2) == entry.at("bf16_sha256").str());
  CHECK(hex(got.digest.data(), 32) == entry.at("digest").str());
}

void fixture_cases(Tally& t) {
  const auto cases = common::json::parse(read_text(g_dir + "/cases.json"));
  for (const auto& entry : cases.at("cases").arr()) {
    const std::string name = entry.at("name").str();
    const auto bytes = read_file(entry.at("file").str());
    const bool is_jpeg = entry.at("format").str() == "jpeg";
    const auto cfg = fixture_config(entry);
    ++t.images;

    const vision::Image im = vision::decode_image(bytes);
    CHECK(im.width == entry.at("width").num() && im.height == entry.at("height").num());
    CHECK(im.rgb.size() == size_t(im.width) * im.height * 3);
    // the header alone gives the decoded size (EXIF orientation applied) and, through patch_grid, transformers' grid
    const vision::ImageInfo info = vision::probe_image(bytes);
    CHECK(info.width == im.width && info.height == im.height);
    std::string format = info.format;
    std::ranges::transform(format, format.begin(), [](char c) { return char(std::tolower(c)); });
    CHECK(format == entry.at("format").str());

    if (!is_jpeg) {
      // PNG, WebP, GIF and BMP decode to PIL's bytes exactly
      if (sha_hex(im.rgb.data(), im.rgb.size()) != entry.at("rgb_sha256").str()) {
        std::fprintf(stderr, "%s: decoded RGB differs from PIL's\n", name.c_str());
        std::exit(1);
      }
      ++t.exact;
    }
    if (entry.find("error")) {
      expect_refusal([&] { vision::preprocess(im, cfg); }, "aspect ratio");
      expect_refusal([&] { vision::patch_grid(info.height, info.width, cfg); }, "aspect ratio");
      ++t.refused;
      continue;
    }
    const auto& grid = entry.at("grid_thw").arr();
    const vision::PatchGrid g = vision::patch_grid(info.height, info.width, cfg);
    CHECK(g.t == grid[0].num() && g.h == grid[1].num() && g.w == grid[2].num());
    CHECK(g.tokens(cfg.merge) == entry.at("tokens").num());
    if (!is_jpeg) {
      check_patches(name, vision::preprocess(im, cfg), entry);
      continue;
    }
    // JPEG: the preprocess is bit-exact on PIL's decoded pixels; the engine's own decode is within a few levels of them
    ++t.jpeg;
    const auto pil = read_file(entry.at("rgb_file").str());
    CHECK(pil.size() == im.rgb.size());
    CHECK(sha_hex(pil.data(), pil.size()) == entry.at("rgb_sha256").str());
    vision::Image from_pil{im.width, im.height, std::vector<uint8_t>(pil.begin(), pil.end())};
    check_patches(name, vision::preprocess(from_pil, cfg), entry);
    int worst = 0;
    for (size_t i = 0; i < pil.size(); ++i) worst = std::max(worst, std::abs(int(pil[i]) - int(im.rgb[i])));
    t.jpeg_decode_max = std::max(t.jpeg_decode_max, worst);
    CHECK(worst <= 3);
    const auto mine = vision::preprocess(im, cfg);
    const auto ref = vision::preprocess(from_pil, cfg);
    CHECK(mine.bf16.size() == ref.bf16.size());
    float patch_max = 0;
    for (size_t i = 0; i < ref.bf16.size(); ++i)
      patch_max = std::max(patch_max, std::abs(common::bf16_to_f32(mine.bf16[i]) - common::bf16_to_f32(ref.bf16[i])));
    t.jpeg_patch_max = std::max(t.jpeg_patch_max, patch_max);
    CHECK(patch_max <= 0.04f);
  }
}

// ---------------------------------------------------------------- digest

void digest_cases() {
  vision::ProcessorConfig cfg = vision::processor_config(g_dir);
  cfg.min_pixels = 1024;
  cfg.max_pixels = 4096;
  vision::Image a{64, 64, std::vector<uint8_t>(64 * 64 * 3)};
  for (size_t i = 0; i < a.rgb.size(); ++i) a.rgb[i] = uint8_t(i * 7 + i / 192);
  const auto p1 = vision::preprocess(a, cfg), p2 = vision::preprocess(a, cfg);
  CHECK(p1.digest == p2.digest);
  CHECK(p1.digest != (std::array<uint8_t, 32>{}));
  vision::Image b = a;
  b.rgb[3 * (30 * 64 + 17) + 1] ^= 0x40;
  CHECK(vision::preprocess(b, cfg).digest != p1.digest);
  // the same patches under another grid shape are another image: two 32 x 32 blocks side by side or one above the other
  vision::Image wide{64, 32, std::vector<uint8_t>(64 * 32 * 3, 90)}, tall{32, 64, std::vector<uint8_t>(32 * 64 * 3, 90)};
  const auto pw = vision::preprocess(wide, cfg), pt = vision::preprocess(tall, cfg);
  CHECK(pw.bf16 == pt.bf16 && pw.grid_h != pt.grid_h);
  CHECK(pw.digest != pt.digest);
  // pinned: the digest of a fixed picture, so a change to its definition shows
  vision::Image flat{32, 32, std::vector<uint8_t>(32 * 32 * 3, 128)};
  const auto pf = vision::preprocess(flat, cfg);
  CHECK(pf.grid_t == 1 && pf.grid_h == 2 && pf.grid_w == 2);
  uint8_t key[44];
  const uint32_t grid[3] = {1, 2, 2};
  std::memcpy(key, grid, 12);
  const auto inner = server::sha256(pf.bf16.data(), pf.bf16.size() * 2);  // 24 KiB: one chunk
  std::memcpy(key + 12, inner.data(), 32);
  CHECK(pf.digest == server::sha256(key, 44));
  for (uint16_t v : pf.bf16) CHECK(v == 0x3b81);  // (128 - 127.5) / 127.5 = 0.00392157, which bf16 rounds up
  std::printf("digest: stable, sensitive to a pixel and to the grid\n");
}

// ---------------------------------------------------------------- refusals and robustness

std::vector<uint8_t> png_header_claiming(uint32_t w, uint32_t h) {
  std::vector<uint8_t> b = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 'I', 'H', 'D', 'R'};
  for (uint32_t v : {w, h})
    for (int s = 24; s >= 0; s -= 8) b.push_back(uint8_t(v >> s));
  for (uint8_t v : std::initializer_list<uint8_t>{8, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 'I', 'D', 'A', 'T', 0x78, 0x01, 0, 0, 0, 0}) b.push_back(v);
  return b;
}

void refusal_cases() {
  // the refusals that need no decode: the probe makes them from the header, and the decode makes them first
  const auto header_refusal = [](const std::vector<uint8_t>& bytes, const char* mentions) {
    expect_refusal([&] { vision::probe_image(bytes); }, mentions);
    expect_refusal([&] { vision::decode_image(bytes); }, mentions);
  };
  // a header claiming more than the megapixel limit is refused before anything is allocated
  header_refusal(png_header_claiming(20000, 20000), "megapixels");
  header_refusal(png_header_claiming(100000, 1001), "megapixels");
  // under the limit, but more pixels than a file this size can hold
  header_refusal(png_header_claiming(9000, 9000), "truncated or corrupt");
  std::vector<uint8_t> jpeg = {0xff, 0xd8, 0xff, 0xc0, 0, 11, 8, 0xff, 0xff, 0xff, 0xff, 1, 1, 0x11, 0, 0xff, 0xd9};
  header_refusal(jpeg, "megapixels");

  // an animated WebP, and one whose header is cut short
  header_refusal(read_file("webp_animated.webp"), "animated");
  const auto webp = std::vector<uint8_t>{'R', 'I', 'F', 'F', 8, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' '};
  header_refusal(webp, "WebP image cannot be decoded");

  // formats named in the refusal
  header_refusal(std::vector<uint8_t>{'I', 'I', '*', 0, 8, 0, 0, 0}, "TIFF");
  expect_refusal([] { vision::decode_image(std::vector<uint8_t>{'I', 'I', '*', 0, 8, 0, 0, 0}); },
                 "send the image as PNG, JPEG, WebP, GIF or BMP");
  header_refusal(std::vector<uint8_t>{0, 0, 0, 0x20, 'f', 't', 'y', 'p', 'a', 'v', 'i', 'f'}, "AVIF");
  header_refusal(std::vector<uint8_t>{'h', 'e', 'l', 'l', 'o'}, "unrecognised");
  header_refusal(std::vector<uint8_t>{}, "unrecognised");
  header_refusal(std::vector<uint8_t>{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}, "PNG");

  // a PNG, JPEG or WebP cut off anywhere is refused (PIL refuses it too); stb would decode the JPEG with gray where
  // data is missing
  for (const char* name : {"rgb_interlaced.png", "rgba16.png", "palette4.png", "jpeg_420.jpg",
                           "jpeg_progressive_420.jpg", "jpeg_gray.jpg", "webp_lossy.webp",
                           "webp_lossless_alpha.webp"}) {
    const auto full = read_file(name);
    const char* format = std::strstr(name, ".png") ? "PNG" : std::strstr(name, ".webp") ? "WebP" : "JPEG";
    vision::decode_image(full);
    for (double frac : {0.3, 0.6, 0.9, 0.99}) {
      const std::vector<uint8_t> cut(full.begin(), full.begin() + size_t(double(full.size()) * frac));
      expect_refusal([&] { vision::decode_image(cut); }, format);
    }
  }

  // a JPEG of more than 100 start-of-scan markers is refused before stb decodes it: jpeg_420.jpg's one scan and a
  // comment segment after SOI that holds 99 more ff da pairs decodes to the fixture's pixels, one pair more is refused
  {
    const auto full = read_file("jpeg_420.jpg");
    const auto with_pairs = [&](size_t pairs) {
      std::vector<uint8_t> out(full.begin(), full.begin() + 2);
      const size_t len = 2 + 2 * pairs;
      out.insert(out.end(), {0xff, 0xfe, uint8_t(len >> 8), uint8_t(len)});
      for (size_t i = 0; i < pairs; ++i) out.insert(out.end(), {0xff, 0xda});
      out.insert(out.end(), full.begin() + 2, full.end());
      return out;
    };
    const vision::Image want = vision::decode_image(full), got = vision::decode_image(with_pairs(99));
    CHECK(got.width == want.width && got.height == want.height && got.rgb == want.rgb);
    header_refusal(with_pairs(100), "JPEG image has 101 scans, over the limit of 100");
    // and one cut before its end-of-image marker
    header_refusal(std::vector<uint8_t>(full.begin(), full.end() - 2), "JPEG image is truncated");
  }

  // truncated and garbled versions of every fixture format never crash: the decoder throws invalid_argument or decodes
  std::mt19937 rng(12345);
  size_t tried = 0, refused = 0;
  for (const char* name : {"rgb_interlaced.png", "palette4.png", "rgba16.png", "gray16.png", "png_exif_orientation_6.png",
                           "jpeg_420.jpg", "jpeg_progressive_420.jpg", "jpeg_gray.jpg", "jpeg_cmyk.jpg", "jpeg_exif_orientation_6.jpg",
                           "webp_lossy.webp", "webp_lossless_alpha.webp", "webp_exif_orientation_6.webp", "gif.gif",
                           "bmp24.bmp", "bmp_palette8.bmp"}) {
    const auto full = read_file(name);
    auto attempt = [&](const std::vector<uint8_t>& data) {
      ++tried;
      try {
        const auto im = vision::decode_image(data);
        CHECK(im.rgb.size() == size_t(im.width) * im.height * 3);
      } catch (const std::invalid_argument&) {
        ++refused;
      }
    };
    for (size_t n = 0; n < full.size(); n += 1 + full.size() / 400) attempt(std::vector<uint8_t>(full.begin(), full.begin() + n));
    for (int round = 0; round < 300; ++round) {
      std::vector<uint8_t> garbled = full;
      const int flips = 1 + int(rng() % 8);
      for (int k = 0; k < flips; ++k) {
        // bias the damage to the first bytes, where the headers are, in half the rounds
        const size_t at = round % 2 ? rng() % std::min<size_t>(garbled.size(), 64) : rng() % garbled.size();
        garbled[at] = uint8_t(rng());
      }
      attempt(garbled);
    }
  }
  CHECK(refused > 0 && refused < tried);
  std::printf("decoder: refusals as stated; %zu truncated or garbled inputs, %zu refused, none crashed\n", tried, refused);
}

// ---------------------------------------------------------------- the header probe at random sizes

// A 24-bit BMP of w x h random pixels (rows bottom-up, each padded to 4 bytes).
std::vector<uint8_t> bmp(uint32_t w, uint32_t h, std::mt19937& rng) {
  const uint32_t stride = (3 * w + 3) & ~3u, size = 54 + stride * h;
  std::vector<uint8_t> b(size);
  const auto put = [&](size_t at, uint32_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) b[at + i] = uint8_t(v >> (8 * i));
  };
  b[0] = 'B';
  b[1] = 'M';
  put(2, size, 4);
  put(10, 54, 4);
  put(14, 40, 4);
  put(18, w, 4);
  put(22, h, 4);
  put(26, 1, 2);
  put(28, 24, 2);
  for (size_t i = 54; i < b.size(); ++i) b[i] = uint8_t(rng());
  return b;
}

// At random sizes and limits, the probe's size is the decoded picture's and patch_grid's grid is preprocess's (or
// both refuse the aspect ratio).
void probe_sizes() {
  std::mt19937 rng(2026);
  const vision::ProcessorConfig base = vision::processor_config(g_dir);
  int cases = 0, refused = 0;
  for (int i = 0; i < 60; ++i) {
    const uint32_t w = 1 + rng() % 700, h = 1 + rng() % (i % 7 == 0 ? 3 : 700);
    const auto bytes = bmp(w, h, rng);
    const vision::ImageInfo info = vision::probe_image(bytes);
    const vision::Image im = vision::decode_image(bytes);
    CHECK(info.width == w && info.height == h && im.width == w && im.height == h);
    vision::ProcessorConfig cfg = base;
    cfg.max_pixels = std::array<uint32_t, 4>{16384, 262144, 1003520, 16777216}[rng() % 4];
    cfg.min_pixels = std::min(cfg.max_pixels, std::array<uint32_t, 3>{1024, 65536, 524288}[rng() % 3]);
    ++cases;
    if (std::max(w, h) > 200 * std::min(w, h)) {
      expect_refusal([&] { vision::patch_grid(info.height, info.width, cfg); }, "aspect ratio");
      expect_refusal([&] { vision::preprocess(im, cfg); }, "aspect ratio");
      ++refused;
      continue;
    }
    const vision::PatchGrid g = vision::patch_grid(info.height, info.width, cfg);
    const vision::Patches p = vision::preprocess(im, cfg);
    CHECK(g.t == p.grid_t && g.h == p.grid_h && g.w == p.grid_w && g.tokens(cfg.merge) == p.tokens(cfg.merge));
  }
  CHECK(refused > 0 && refused < cases);
  std::printf("probe: %d random sizes, the header's grid is preprocess's (%d aspect-ratio refusals)\n", cases, refused);
}

// ---------------------------------------------------------------- memory

// A buffer an image needs that cannot be allocated is std::bad_alloc (the server's 503: its host memory, not the image,
// is at fault - the image's peak is charged from its header within the size limits), stb_image's own allocation
// failure included: each case runs with the address space capped 100 MB above what the process maps.
void memory_cases() {
  const auto expect_no_memory = [](const std::function<void()>& fn) {
    try {
      fn();
    } catch (const std::bad_alloc&) {
      return;
    }
    std::fprintf(stderr, "expected std::bad_alloc\n");
    std::exit(1);
  };
  const auto capped = [](const std::function<void()>& fn) {
    rlimit old{};
    CHECK(getrlimit(RLIMIT_AS, &old) == 0);
    size_t pages = 0;
    std::ifstream("/proc/self/statm") >> pages;
    rlimit cap = old;
    cap.rlim_cur = pages * size_t(sysconf(_SC_PAGESIZE)) + (size_t(100) << 20);
    CHECK(setrlimit(RLIMIT_AS, &cap) == 0);
    fn();
    CHECK(setrlimit(RLIMIT_AS, &old) == 0);
  };
  // a 12 KB PNG claiming 10,000 x 10,000, within every header limit: the 300 MB its stream inflates to is the decode's
  // first large buffer (IHDR, one IDAT of 12,300 bytes, IEND)
  std::vector<uint8_t> png = png_header_claiming(10000, 10000);
  png.resize(33);
  png.insert(png.end(), {0, 0, 0x30, 0x0c, 'I', 'D', 'A', 'T', 0x78, 0x01});
  png.resize(png.size() + 12300 - 2 + 4);
  png.insert(png.end(), {0, 0, 0, 0, 'I', 'E', 'N', 'D', 0, 0, 0, 0});
  capped([&] { expect_no_memory([&] { vision::decode_image(png); }); });
  // 4,096 x 4,096 at 16,777,216 pixels is not resized, and its 201 MB of patches are the first large buffer
  const vision::Image big{4096, 4096, std::vector<uint8_t>(size_t(4096) * 4096 * 3, 7)};
  vision::ProcessorConfig cfg = vision::processor_config(g_dir);
  cfg.min_pixels = cfg.max_pixels = 4096 * 4096;
  capped([&] { expect_no_memory([&] { vision::preprocess(big, cfg); }); });
  // Inkling: 8,000 x 4,000 is 20,000 tokens of 9,600 bytes, 192 MB of patches
  const vision::Picture wide{vision::Image{8000, 4000, std::vector<uint8_t>(size_t(8000) * 4000 * 3, 7)}, {}};
  const vision::InklingProcessorConfig ink{40, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, "<|unused_200054|>"};
  capped([&] { expect_no_memory([&] { vision::preprocess_inkling(wide, ink, 20, 1u << 20); }); });
  std::printf("memory: a decode or preprocess buffer that cannot be allocated is std::bad_alloc\n");
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 2);
  if (!vision::webp_available()) {
    std::printf("SKIP: libwebp7 (libwebp.so.7) is not installed; the WebP fixtures need it\n");
    return 77;
  }
  g_dir = argv[1];
  smart_resize_sweep();
  min_pixels_cases();
  processor_config_cases();
  identity_cases();
  data_url_cases();
  Tally t;
  fixture_cases(t);
  std::printf("fixtures: %d images; %d bit-exact decodes (PNG, WebP, GIF, BMP) and patches, %d refused for aspect "
              "ratio; %d JPEG: patches from PIL's pixels bit-exact, own decode within %d levels (end to end within "
              "%.4f)\n",
              t.images, t.exact, t.refused, t.jpeg, t.jpeg_decode_max, double(t.jpeg_patch_max));
  digest_cases();
  refusal_cases();
  probe_sizes();
  memory_cases();
  std::printf("image_test: ok\n");
  return 0;
}
