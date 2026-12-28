// Host-side image input for Muse Glimmer 1.5's vision tower (src/vision/muse_image.h) against transformers 5.27's
// MuseGlimmerImageProcessor, from the fixtures tools/oracle/muse_image_fixtures.py wrote: the resize target of every
// size of its sweep, every fixture decoded and preprocessed bit-exact (JPEG pixels, which stb_image decodes within a
// few levels of libjpeg-turbo, are checked from PIL's pixels and from our own within a stated tolerance), the patch
// layout, the digest, the processor_config.json refusals and the token cap. Host only.
//   muse_image_test <tests/vision/muse_fixtures> <tests/vision/fixtures>
// The second directory holds the encoded inputs the cases name and PIL's pixels of the JPEG ones
// (qwen4_image_fixtures.py).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <string>

#include "check.h"
#include "common/bf16.h"
#include "common/json.h"
#include "server/sha256.h"
#include "vision/muse_image.h"

namespace {

std::string g_dir, g_qwen;

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in.good());
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}
std::string read_text(const std::string& path) {
  const auto b = read_file(path);
  return std::string(b.begin(), b.end());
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

// muse_image_fixtures.py's `pattern`: every channel a different ramp of the pixel's column and row.
vision::Image pattern(uint32_t w, uint32_t h) {
  vision::Image im{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
  for (uint32_t y = 0; y < h; ++y)
    for (uint32_t x = 0; x < w; ++x) {
      uint8_t* p = &im.rgb[(size_t(y) * w + x) * 3];
      p[0] = uint8_t(x * 3 + y);
      p[1] = uint8_t(y * 5 + 17);
      p[2] = uint8_t(x * 7 + y * 2);
    }
  return im;
}
vision::Image flat(uint32_t w, uint32_t h, uint8_t v) { return {w, h, std::vector<uint8_t>(size_t(w) * h * 3, v)}; }

uint16_t norm(float v) { return common::f32_to_bf16((v - 127.5f) / 127.5f); }

// A PNG of a few KB whose header claims width x height pixels of 8-bit RGB; its pixel data is no deflate stream.
std::vector<uint8_t> png_header(uint32_t width, uint32_t height, uint32_t idat) {
  std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 'I', 'H', 'D', 'R'};
  for (const uint32_t v : {width, height})
    for (int s = 24; s >= 0; s -= 8) png.push_back(uint8_t(v >> s));
  for (const uint8_t v : std::initializer_list<uint8_t>{8, 2, 0, 0, 0, 0, 0, 0, 0}) png.push_back(v);
  for (int s = 24; s >= 0; s -= 8) png.push_back(uint8_t(idat >> s));
  for (const char c : {'I', 'D', 'A', 'T'}) png.push_back(uint8_t(c));
  png.resize(png.size() + idat + 4);
  for (const uint8_t v : std::initializer_list<uint8_t>{0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82})
    png.push_back(v);
  return png;
}

// ---------------------------------------------------------------- processor_config

void processor_config_cases() {
  const auto cfg = vision::muse_processor_config(g_dir);
  CHECK(cfg.patch_size == 14 && cfg.merge_size == 2 && cfg.temporal_patch_size == 2 && cfg.max_image_tokens == 4096);
  CHECK(cfg.tile() == 28 && cfg.rescale_factor == float(1.0 / 255.0));
  for (int c = 0; c < 3; ++c) CHECK(cfg.mean[c] == 0.5f && cfg.std[c] == 0.5f);

  const auto dir = std::filesystem::temp_directory_path() / "b70_muse_image_test_config";
  std::filesystem::create_directories(dir);
  const std::string good = read_text(g_dir + "/processor_config.json");
  auto expect_error = [&](const std::string& text, const char* mentions) {
    std::ofstream(dir / "processor_config.json", std::ios::binary) << text;
    try {
      vision::muse_processor_config(dir.string());
    } catch (const std::runtime_error& e) {
      CHECK(std::string(e.what()).find(mentions) != std::string::npos);
      return;
    }
    std::fprintf(stderr, "muse_processor_config accepted a config with a bad %s\n", mentions);
    std::exit(1);
  };
  // the first occurrence: the image processor's block comes before the video processor's
  auto replaced = [&](const std::string& from, const std::string& to) {
    std::string t = good;
    const size_t at = t.find(from);
    CHECK(at != std::string::npos);
    return t.replace(at, from.size(), to);
  };
  std::filesystem::remove(dir / "processor_config.json");
  try {
    vision::muse_processor_config(dir.string());
    CHECK(false);
  } catch (const std::runtime_error& e) {
    CHECK(std::string(e.what()).find("processor_config.json") != std::string::npos);
  }
  expect_error(replaced("MuseGlimmerImageProcessor", "Qwen2VLImageProcessor"), "image_processor_type");
  expect_error(replaced("\"image_processor\"", "\"image_processors\""), "image_processor");
  expect_error(replaced("\"do_resize\": true", "\"do_resize\": false"), "do_resize");
  expect_error(replaced("\"do_rescale\": true", "\"do_rescale\": false"), "do_rescale");
  expect_error(replaced("\"do_normalize\": true", "\"do_normalize\": false"), "do_normalize");
  expect_error(replaced("\"patch_size\": 14", "\"patch_size\": 0"), "patch_size");
  expect_error(replaced("\"max_image_tokens\": 4096", "\"max_image_token\": 4096"), "max_image_tokens");
  expect_error(replaced("\"image_std\": [\n      0.5,", "\"image_std\": [\n      0.0,"), "image_std");
  std::filesystem::remove_all(dir);
  std::printf("processor_config: read, and refused when it names another processor or turns a step off\n");
}

// ---------------------------------------------------------------- the resize target

// muse_image_fixtures.py's SIZES at each of its CAPS, against the processor's (rows, cols) of smart_resize.u16.
void resize_cases() {
  const auto cfg = vision::muse_processor_config(g_dir);
  std::vector<std::pair<uint32_t, uint32_t>> sizes;   // (height, width)
  for (uint32_t a = 1; a <= 2100; ++a) sizes.push_back({a, a});
  for (uint32_t h = 20; h < 2200; h += 37)
    for (uint32_t w = 20; w < 2200; w += 41) sizes.push_back({h, w});
  for (const auto& s : std::initializer_list<std::pair<uint32_t, uint32_t>>{
           {1, 5000}, {5000, 1}, {3, 600}, {600, 3}, {28, 114660}, {114660, 28}, {4096, 4096}, {8000, 6000},
           {1, 200000}, {200000, 1}})
    sizes.push_back(s);
  const auto want = read_file(g_dir + "/smart_resize.u16");
  CHECK(want.size() == 2 * sizes.size() * 4);
  size_t i = 0, between = 0, up = 0, over = 0;
  for (const uint32_t cap : {4096u, 256u})
    for (const auto& [h, w] : sizes) {
      const uint32_t rows = uint32_t(want[4 * i] | want[4 * i + 1] << 8),
                     cols = uint32_t(want[4 * i + 2] | want[4 * i + 3] << 8);
      ++i;
      const auto [rh, rw] = vision::muse_smart_resize(h, w, 28, cap);
      if (rh != rows * 28 || rw != cols * 28) {
        std::fprintf(stderr, "smart_resize(%u, %u) under %u tokens is %u x %u tiles, transformers gives %u x %u\n", h, w,
                     cap, rh / 28, rw / 28, rows, cols);
        std::exit(1);
      }
      // a square whose side is between two tile counts and within the cap: both grids keep the aspect ratio
      if (h == w && h % 28 != 0 && h > 28 && uint64_t(h / 28 + 1) * (h / 28 + 1) <= cap) {
        ++between;
        up += rows == h / 28 + 1;
      }
      // the grid from the size: the same, or refused where the processor's nearest grid is over the cap
      if (uint64_t(rows) * cols > cap) {
        ++over;
        expect_refusal([&] { vision::muse_patch_grid(h, w, cfg, cap); }, "over the limit of");
      } else {
        CHECK(vision::muse_patch_grid(h, w, cfg, cap) == (vision::PatchGrid{1, rows * 2, cols * 2}));
      }
    }
  CHECK(i == 2 * sizes.size() && between > 0 && up > 0 && up < between && over == 6);
  std::printf("resize: %zu sizes under 4,096 and 256 tokens give the processor's grid; of %zu squares between two "
              "tile counts %zu take the larger; %zu long thin pictures over the cap are refused\n",
              sizes.size(), between, up, over);

  struct ResizeCase {
    uint32_t h, w, cap, want_h, want_w;
  };
  const ResizeCase cases[] = {
      {28, 28, 4096, 28, 28},       {10, 10, 4096, 28, 28},      {1080, 1920, 4096, 1092, 1932},
      {4000, 3000, 4096, 2044, 1540}, {4000, 3000, 256, 504, 392}, {50, 2000, 4096, 56, 2016},
      {512, 208, 4096, 532, 224},   {1024, 1024, 4096, 1036, 1036}, {1000, 1000, 4096, 1008, 1008},
      {500, 500, 4096, 476, 476},
  };
  for (const auto& c : cases) {
    const auto [rh, rw] = vision::muse_smart_resize(c.h, c.w, 28, c.cap);
    if (rh != c.want_h || rw != c.want_w) {
      std::fprintf(stderr, "smart_resize(%u, %u, %u) = (%u, %u), want (%u, %u)\n", c.h, c.w, c.cap, rh, rw, c.want_h,
                   c.want_w);
      std::exit(1);
    }
  }
  expect_refusal([] { (void)vision::muse_smart_resize(0, 100, 28, 4096); }, "no pixels");
  expect_refusal([] { (void)vision::muse_smart_resize(100, 0, 28, 4096); }, "no pixels");
  expect_refusal([&] { vision::muse_patch_grid(1, 200000, cfg, 4096); },
                 "image is 200000 x 1 pixels: 7143 x 1 = 7143 image tokens (28 x 28 pixels each), over the limit of "
                 "4096");
}

// ---------------------------------------------------------------- what is taken and what is refused

void limit_cases() {
  const auto cfg = vision::muse_processor_config(g_dir);
  // A 12 KB PNG whose header claims 10,000 x 10,000 pixels, the largest picture the decoder takes (100 MP): the probe
  // reads its size and the grid is the cap's 64 x 64 tiles - any picture is resized under the cap, whatever its size.
  const auto big = png_header(10000, 10000, 12240);
  const vision::ImageInfo info = vision::probe_image(big);
  CHECK(info.width == 10000 && info.height == 10000);
  CHECK(vision::muse_patch_grid(info.height, info.width, cfg, 4096).tokens(2) == 4096);
  CHECK(vision::muse_patch_grid(info.height, info.width, cfg, 1024).tokens(2) == 1024);
  // one more pixel a side is over the decoder's limit: refused from the header
  expect_refusal([] { vision::probe_image(png_header(10001, 10000, 12240)); }, "pixels");
  // A picture 200,000 pixels wide and one high has no grid within the cap: refused from its header, nothing decoded.
  const auto thin = png_header(200000, 1, 1024);
  const vision::ImageInfo thin_info = vision::probe_image(thin);
  CHECK(thin_info.width == 200000 && thin_info.height == 1);
  expect_refusal([&] { vision::muse_patch_grid(thin_info.height, thin_info.width, cfg, 4096); }, "7143 image tokens");
  // and by the preprocess itself, before it resizes
  expect_refusal([&] { vision::preprocess_muse(flat(200000, 1, 9), cfg); }, "over the limit of 4096");
  expect_refusal([&] { vision::preprocess_muse(flat(1, 200000, 9), cfg); }, "1 x 7143 = 7143 image tokens");
  // the cap is the smaller of the processor's and the caller's
  CHECK(vision::preprocess_muse(flat(300, 300, 9), cfg, 16).tokens(2) == 16);
  CHECK(vision::preprocess_muse(flat(280, 280, 9), cfg, 100000).tokens(2) == 100);
  std::printf("limits: 10,000 x 10,000 is 4,096 tokens from its header; 200,000 x 1 is refused from its header\n");
}

// ---------------------------------------------------------------- fixtures

struct Tally {
  int images = 0, exact = 0, jpeg = 0, patterns = 0, arrays = 0, jpeg_decode_max = 0;
  float jpeg_patch_max = 0;
};

// The resized picture the patches were cut from: each value's 8-bit level (the 256 levels' bf16 values are distinct).
std::vector<uint8_t> resized_of(const vision::Patches& p) {
  std::array<int, 65536> level;
  level.fill(-1);
  for (int v = 0; v < 256; ++v) {
    CHECK(level[norm(float(v))] == -1);
    level[norm(float(v))] = v;
  }
  const uint32_t w = p.grid_w * 14;
  std::vector<uint8_t> rgb(size_t(p.grid_h) * 14 * w * 3);
  for (uint32_t gh = 0; gh < p.grid_h; ++gh)
    for (uint32_t gw = 0; gw < p.grid_w; ++gw)
      for (uint32_t c = 0; c < 3; ++c)
        for (uint32_t y = 0; y < 14; ++y)
          for (uint32_t x = 0; x < 14; ++x) {
            const int v = level[p.bf16[(size_t(gh) * p.grid_w + gw) * 1176 + (c * 14 + y) * 14 + x]];
            CHECK(v >= 0);
            rgb[((size_t(gh) * 14 + y) * w + gw * 14 + x) * 3 + c] = uint8_t(v);
          }
  return rgb;
}

void check_patches(const std::string& name, const vision::Patches& got, const common::json::Value& entry) {
  const auto& grid = entry.at("grid_thw").arr();
  CHECK(got.grid_t == grid[0].num() && got.grid_h == grid[1].num() && got.grid_w == grid[2].num());
  CHECK(got.tokens(2) == entry.at("tokens").num());
  CHECK(got.bf16.size() == size_t(got.grid_h) * got.grid_w * 1176);
  const auto& size = entry.at("resized").arr();
  CHECK(got.grid_h * 14 == size[0].num() && got.grid_w * 14 == size[1].num());
  const std::vector<uint8_t> resized = resized_of(got);
  if (sha_hex(resized.data(), resized.size()) != entry.at("resized_sha256").str()) {
    std::fprintf(stderr, "%s: the resized pixels differ from transformers'\n", name.c_str());
    std::exit(1);
  }
  if (const auto* f = entry.find("bf16_file")) {
    const auto want = read_file(g_dir + "/" + f->str());
    CHECK(want.size() == got.bf16.size() * 2);
    for (size_t i = 0; i < got.bf16.size(); ++i)
      if (uint16_t(want[2 * i] | want[2 * i + 1] << 8) != got.bf16[i]) {
        std::fprintf(stderr, "%s: patch %zu value %zu is %04x, transformers gives %04x\n", name.c_str(), i / 1176,
                     i % 1176, got.bf16[i], want[2 * i] | want[2 * i + 1] << 8);
        std::exit(1);
      }
  }
  if (sha_hex(got.bf16.data(), got.bf16.size() * 2) != entry.at("bf16_sha256").str()) {
    std::fprintf(stderr, "%s: the bf16 patches differ from transformers' (the resized pixels are equal)\n", name.c_str());
    std::exit(1);
  }
  CHECK(hex(got.digest.data(), 32) == entry.at("digest").str());
}

void fixture_cases(Tally& t) {
  const auto cfg = vision::muse_processor_config(g_dir);
  const auto cases = common::json::parse(read_text(g_dir + "/cases.json"));
  for (const auto& entry : cases.at("cases").arr()) {
    const std::string name = entry.at("name").str();
    const uint32_t cap = uint32_t(entry.at("cap").num());
    const uint32_t width = uint32_t(entry.at("width").num()), height = uint32_t(entry.at("height").num());
    const auto& grid = entry.at("grid_thw").arr();
    const vision::PatchGrid want_grid{uint32_t(grid[0].num()), uint32_t(grid[1].num()), uint32_t(grid[2].num())};
    ++t.images;
    if (entry.find("bf16_file") != nullptr) ++t.arrays;

    if (entry.at("format").str() == "pattern") {
      const vision::Image im = pattern(width, height);
      CHECK(sha_hex(im.rgb.data(), im.rgb.size()) == entry.at("rgb_sha256").str());
      CHECK(vision::muse_patch_grid(height, width, cfg, cap) == want_grid);
      check_patches(name, vision::preprocess_muse(im, cfg, cap), entry);
      ++t.patterns;
      continue;
    }
    const auto bytes = read_file(g_qwen + "/" + entry.at("file").str());
    const bool is_jpeg = entry.at("format").str() == "jpeg";
    const vision::Image im = vision::decode_image(bytes);
    CHECK(im.width == width && im.height == height && im.rgb.size() == size_t(width) * height * 3);
    // the header alone gives the decoded size and, through muse_patch_grid, transformers' grid
    const vision::ImageInfo info = vision::probe_image(bytes);
    CHECK(info.width == im.width && info.height == im.height);
    CHECK(vision::muse_patch_grid(info.height, info.width, cfg, cap) == want_grid);

    if (!is_jpeg) {
      // PNG, WebP, GIF and BMP decode to the processor's picture exactly
      if (sha_hex(im.rgb.data(), im.rgb.size()) != entry.at("rgb_sha256").str()) {
        std::fprintf(stderr, "%s: decoded RGB differs from the processor's picture\n", name.c_str());
        std::exit(1);
      }
      ++t.exact;
      check_patches(name, vision::preprocess_muse(im, cfg, cap), entry);
      continue;
    }
    // JPEG: the preprocess is bit-exact on PIL's decoded pixels; the engine's own decode is within a few levels of them
    ++t.jpeg;
    const auto pil = read_file(g_qwen + "/" + entry.at("rgb_file").str());
    CHECK(pil.size() == im.rgb.size());
    CHECK(sha_hex(pil.data(), pil.size()) == entry.at("rgb_sha256").str());
    const vision::Image from_pil{im.width, im.height, std::vector<uint8_t>(pil.begin(), pil.end())};
    const vision::Patches ref = vision::preprocess_muse(from_pil, cfg, cap);
    check_patches(name, ref, entry);
    int worst = 0;
    for (size_t i = 0; i < pil.size(); ++i) worst = std::max(worst, std::abs(int(pil[i]) - int(im.rgb[i])));
    t.jpeg_decode_max = std::max(t.jpeg_decode_max, worst);
    CHECK(worst <= 3);
    const vision::Patches mine = vision::preprocess_muse(im, cfg, cap);
    CHECK(mine.bf16.size() == ref.bf16.size());
    float patch_max = 0;
    for (size_t i = 0; i < ref.bf16.size(); ++i)
      patch_max = std::max(patch_max, std::abs(common::bf16_to_f32(mine.bf16[i]) - common::bf16_to_f32(ref.bf16[i])));
    t.jpeg_patch_max = std::max(t.jpeg_patch_max, patch_max);
    // 3 levels of the decode, 0.0235 of the normalised range, through the resize's weights: 0.0254 on these files
    CHECK(patch_max <= 0.04f);
  }
}

// ---------------------------------------------------------------- layout, digest

void picture_cases() {
  const auto cfg = vision::muse_processor_config(g_dir);
  // Patch layout on a picture that needs no resize: raster patch order, inside a patch (frame, channel, row, column),
  // the one frame written twice.
  const vision::Image im = pattern(56, 28);
  const vision::Patches p = vision::preprocess_muse(im, cfg);
  CHECK(p.grid_t == 1 && p.grid_h == 2 && p.grid_w == 4 && p.bf16.size() == 8 * 1176);
  const uint16_t* row6 = &p.bf16[6 * 1176];   // patch (1, 2): pixels from (14, 28)
  for (int t = 0; t < 2; ++t)
    for (int c = 0; c < 3; ++c)
      for (uint32_t py = 0; py < 14; ++py)
        for (uint32_t px = 0; px < 14; ++px)
          CHECK(row6[((t * 3 + c) * 14 + py) * 14 + px] == norm(float(im.rgb[(size_t(14 + py) * 56 + (28 + px)) * 3 + c])));

  // a picture of one colour stays that colour through the resize, down and up
  for (const auto& [w, h] : std::initializer_list<std::pair<uint32_t, uint32_t>>{{150, 100}, {9, 5}, {3000, 2500}}) {
    vision::Image one = flat(w, h, 0);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
      one.rgb[3 * i + 0] = 64;
      one.rgb[3 * i + 1] = 128;
      one.rgb[3 * i + 2] = 200;
    }
    const vision::Patches pf = vision::preprocess_muse(one, cfg);
    const uint8_t cols[3] = {64, 128, 200};
    for (size_t i = 0; i < pf.bf16.size(); ++i) CHECK(pf.bf16[i] == norm(float(cols[(i % 588) / 196])));
  }

  // the digest: the same picture gives the same one; a pixel, a channel or the grid's shape changes it
  const vision::Patches p1 = vision::preprocess_muse(flat(56, 56, 128), cfg);
  CHECK(p1.digest == vision::preprocess_muse(flat(56, 56, 128), cfg).digest);
  CHECK(p1.digest != (std::array<uint8_t, 32>{}));
  CHECK(p1.digest == vision::patches_digest(1, 4, 4, p1.bf16));
  vision::Image b = flat(56, 56, 128);
  b.rgb[3 * (30 * 56 + 17) + 1] ^= 0x40;
  CHECK(vision::preprocess_muse(b, cfg).digest != p1.digest);
  const vision::Patches pw = vision::preprocess_muse(flat(56, 28, 90), cfg), pt = vision::preprocess_muse(flat(28, 56, 90), cfg);
  CHECK(pw.bf16 == pt.bf16 && pw.grid_h != pt.grid_h && pw.digest != pt.digest);
  // two different pictures of one size: the same grid and token count, different digests
  const vision::Patches s1 = vision::preprocess_muse(pattern(640, 480), cfg);
  vision::Image other = pattern(640, 480);
  for (uint8_t& v : other.rgb) v = uint8_t(255 - v);
  const vision::Patches s2 = vision::preprocess_muse(other, cfg);
  CHECK(s1.grid_h == s2.grid_h && s1.grid_w == s2.grid_w && s1.digest != s2.digest);
  std::printf("layout and digest: pass\n");

  // random sizes and caps: muse_patch_grid from the size alone is preprocess_muse's grid, within the cap
  std::mt19937 rng(2026);
  for (int i = 0; i < 200; ++i) {
    const uint32_t w = 1 + rng() % 600, h = 1 + rng() % 600, cap = 1 + rng() % 300;
    const vision::PatchGrid g = vision::muse_patch_grid(h, w, cfg, cap);
    const vision::Patches q = vision::preprocess_muse(flat(w, h, uint8_t(rng())), cfg, cap);
    CHECK(q.grid_t == 1 && q.grid_h == g.h && q.grid_w == g.w && g.tokens(2) <= cap && g.h % 2 == 0 && g.w % 2 == 0);
  }
  std::printf("grid: 200 random sizes and caps, the size's grid is preprocess_muse's\n");
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 3);
  if (!vision::webp_available()) {
    std::printf("SKIP: libwebp7 (libwebp.so.7) is not installed; the WebP fixtures need it\n");
    return 77;
  }
  g_dir = argv[1];
  g_qwen = argv[2];
  processor_config_cases();
  resize_cases();
  limit_cases();
  Tally t;
  fixture_cases(t);
  std::printf("fixtures: %d images; %d bit-exact decodes (PNG, WebP, GIF, BMP) and patches, %d computed pictures (%d "
              "kept whole); %d JPEG: patches from PIL's pixels bit-exact, own decode within %d levels (end to end "
              "within %.4f)\n",
              t.images, t.exact, t.patterns, t.arrays, t.jpeg, t.jpeg_decode_max, double(t.jpeg_patch_max));
  picture_cases();
  std::printf("muse_image_test: ok\n");
  return 0;
}
