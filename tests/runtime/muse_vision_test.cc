// muse_vision_test - Muse Glimmer 1.5's image path (vision::preprocess_muse on the host, runtime::vision::MuseTower on
// the card) against transformers' MuseGlimmerImageProcessor and MuseGlimmerModel.get_image_features, which
// tools/oracle/muse_vision_ref.py ran on the CPU in fp32 on the checkpoint's bf16 weights:
//
//   muse_vision_test <snapshot dir | repo id> <oracle dir> [--write] [case ...]
//
// --write also writes the card's image tokens beside the reference's (<case>/out.card, bf16), for a text model's judge.
// <oracle dir> holds one directory a case (case.json, rgb.u8, patches.bf16, out.f32): a computed square, screenshot,
// wide, tall and small picture, and encoded files. Every case is encoded twice on one tower built for the largest.
//
//   1. bytes: the tower's two allocations are weight_bytes + scratch_bytes
//   2. refusals: an image over max_patches, a grid of more than one frame and an odd grid throw
//   3. the pixels: preprocess_muse of a computed case's picture gives the processor's grid and its patches, every bf16
//      word (a case from an encoded file keeps load_image's picture, before the processor paints a transparency key:
//      tests/vision/muse_image_test.cc holds those files to the processor)
//   4. the features: the image tokens [tokens][6656] against the fp32 run, a row's cosine and the largest difference;
//      and the stages the reference writes too, so that a difference can be placed: the embedded patches after ln_pre,
//      block 0's and the last block's output, the tower's output after the pixel shuffle.
//      The bars, in 1 - cosine of a row to the fp32 run's, the mean and the worst row (tools/oracle/muse_vision_bars.txt
//      has the numbers behind them):
//        embed     3e-5 / 1e-4       block12   1e-4 / 3.5e-4
//        block0    3e-5 / 1.2e-4     block24   3e-4 / 1e-2
//        block36, block48, last, tower, out: 3 times the distance of the reference's own bf16 run at that stage, at
//        least 2.7e-2 / 0.38, 7.4e-2 / 0.75, 9.7e-3 / 1.11, 0.42 / 1.00 and 0.18 / 0.70
//      The late stages are a gross check: one channel of the residual stream grows past 25,000, where a bf16 step is
//      128 and more, and each layer norm subtracts the row's mean, so its rounding alone shifts every other channel.
//      The early ones place a difference: a wrong position read shows at embed, one wrong block at the next stage kept.
//   5. determinism: the second encode is bitwise the first
//
// Prints each case's numbers and encode times (the first call includes the kernels' first launch). Exit 77 (SKIP)
// without a card, a snapshot with Muse's vision tower or the oracle directory.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "l0/context.h"
#include "loader/snapshot.h"
#include "runtime/vision/muse_tower.h"
#include "vision/muse_image.h"

namespace {
namespace fs = std::filesystem;
namespace rv = runtime::vision;

template <class T>
std::vector<T> read_raw(const fs::path& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  CHECK(f.good());
  std::vector<T> v(size_t(f.tellg()) / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
  return v;
}

// the patch grid is [1, rows, cols] in patches; an image token is 2 x 2 of them
struct Case {
  std::string name;
  uint32_t width = 0, height = 0, t = 0, h = 0, w = 0;
  bool computed = false;   // the reference's own picture, not an encoded file's
  fs::path dir;
  uint32_t patches() const { return t * h * w; }
  uint32_t tokens() const { return patches() / 4; }
};

Case load_case(const fs::path& dir) {
  Case c;
  c.name = dir.filename().string();
  c.dir = dir;
  const common::json::Value j = loader::read_json((dir / "case.json").string());
  const auto& image = j.at("image").arr();
  const auto& grid = j.at("grid").arr();
  CHECK_EQ(image.size(), size_t(2));
  CHECK_EQ(grid.size(), size_t(3));
  c.width = uint32_t(image[0].num());
  c.height = uint32_t(image[1].num());
  c.t = uint32_t(grid[0].num());
  c.h = uint32_t(grid[1].num());
  c.w = uint32_t(grid[2].num());
  c.computed = j.at("source").str() == "synthetic";
  return c;
}

struct Gap {
  double mean_cos = 0, min_cos = 1, max_abs = 0, max_ref = 0;
  uint32_t worst = 0;
  bool finite = true;
};
// `a` against the reference `ref`, both [rows][cols]
Gap gap(const std::vector<float>& a, const std::vector<float>& ref, size_t rows, size_t cols) {
  CHECK_EQ(a.size(), rows * cols);
  CHECK_EQ(ref.size(), rows * cols);
  Gap g;
  for (size_t r = 0; r < rows; ++r) {
    double dot = 0, na = 0, nb = 0;
    for (size_t c = 0; c < cols; ++c) {
      const double x = a[r * cols + c], y = ref[r * cols + c];
      g.finite &= std::isfinite(x);
      dot += x * y;
      na += x * x;
      nb += y * y;
      g.max_abs = std::max(g.max_abs, std::fabs(x - y));
      g.max_ref = std::max(g.max_ref, std::fabs(y));
    }
    const double cos = na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : 0.0;
    g.mean_cos += cos;
    if (cos < g.min_cos) {
      g.min_cos = cos;
      g.worst = uint32_t(r);
    }
  }
  g.mean_cos /= double(rows);
  return g;
}
std::vector<float> widen(const std::vector<uint16_t>& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = common::bf16_to_f32(v[i]);
  return f;
}

struct Bar {
  double mean, worst;
  bool gross = false;   // three times the bf16 run's own distance where that is more
};

// One stage of a case, ours (bf16 words) against <stage>.f32, beside the reference's bf16 run (<stage>.bf16) where the
// case holds it. False when outside the stage's bars.
bool judge(const fs::path& dir, const std::string& stage, const std::vector<uint16_t>& ours, size_t rows, size_t cols,
           const Bar& bar) {
  const fs::path f32 = dir / (stage + ".f32"), bf16 = dir / (stage + ".bf16");
  if (!fs::exists(f32)) return true;
  const std::vector<float> ref = read_raw<float>(f32);
  const Gap g = gap(widen(ours), ref, rows, cols);
  const double mean = 1.0 - g.mean_cos, worst = 1.0 - g.min_cos;
  double mean_bar = bar.mean, worst_bar = bar.worst;
  std::string twin = "no bf16 run";
  if (fs::exists(bf16)) {
    const Gap b = gap(widen(read_raw<uint16_t>(bf16)), ref, rows, cols);
    if (bar.gross) {
      mean_bar = std::max(mean_bar, 3 * (1.0 - b.mean_cos));
      worst_bar = std::max(worst_bar, 3 * (1.0 - b.min_cos));
    }
    char text[120];
    std::snprintf(text, sizeof text, "bf16 run %.2e / %.2e / %.4g", 1.0 - b.mean_cos, 1.0 - b.min_cos, b.max_abs);
    twin = text;
  }
  const bool ok = g.finite && mean <= mean_bar && worst <= worst_bar;
  std::printf("  %-7s 1 - cos to fp32: mean %.2e, worst row %.2e (row %u), max|d| %.4g of %.4g | %s  %s\n", stage.c_str(),
              mean, worst, g.worst, g.max_abs, g.max_ref, twin.c_str(),
              ok ? "ok" : "**OUTSIDE THE BARS**");
  return ok;
}

bool throws(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <snapshot dir | repo id> <oracle dir> [--write] [case ...]\n", argv[0]);
    return 2;
  }
  std::string snap;
  try {
    snap = loader::resolve_snapshot(argv[1]);
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  if (!rv::has_muse_vision(snap)) {
    std::printf("SKIP: %s holds no Muse Glimmer vision tower\n", snap.c_str());
    return 77;
  }
  const fs::path root = argv[2];
  std::vector<Case> cases;
  bool write = false;
  for (int i = 3; i < argc; ++i) {
    if (std::string(argv[i]) == "--write") write = true;
    else cases.push_back(load_case(root / argv[i]));
  }
  if (cases.empty() && fs::is_directory(root)) {
    std::vector<fs::path> dirs;
    for (const auto& e : fs::directory_iterator(root))
      if (fs::exists(e.path() / "case.json")) dirs.push_back(e.path());
    std::sort(dirs.begin(), dirs.end());
    for (const auto& d : dirs) cases.push_back(load_case(d));
  }
  if (cases.empty()) {
    std::printf("SKIP: no oracle cases under %s (tools/oracle/muse_vision_ref.py writes them)\n", root.c_str());
    return 77;
  }
  // the card last: a box without the snapshot or the oracle skips on those
  uint32_t gpus = 0;
  try {
    gpus = l0::Context::gpu_count();
  } catch (const std::exception&) {   // no Level Zero driver at all
  }
  if (gpus == 0) {
    std::printf("SKIP: no Level Zero GPU\n");
    return 77;
  }

  const rv::MuseDesc d = rv::muse_vision_desc(snap);
  const vision::MuseProcessorConfig cfg = vision::muse_processor_config(snap);
  uint32_t max_patches = 0;
  for (const Case& c : cases) max_patches = std::max(max_patches, c.patches());
  l0::Context ctx(0);
  std::printf("vision tower: weights %zu B, scratch %zu B for %u patches\n", rv::weight_bytes(d),
              rv::scratch_bytes(d, max_patches), max_patches);
  rv::MuseTower tower(ctx, snap, d, max_patches);
  CHECK_EQ(tower.device_bytes(), rv::weight_bytes(d) + rv::scratch_bytes(d, max_patches));

  std::vector<uint16_t> sink(size_t(max_patches) / 4 * d.text_hidden);
  const std::vector<uint16_t> none(size_t(max_patches + 4) * d.patch_dim());
  CHECK(throws([&] { tower.encode(none.data(), 2, 2, 2, sink.data()); }));                 // more than one frame
  CHECK(throws([&] { tower.encode(none.data(), 1, 2, max_patches / 2 + 2, sink.data()); }));   // over max_patches
  CHECK(throws([&] { tower.encode(none.data(), 1, 3, 2, sink.data()); }));                 // an odd grid

  bool ok = true;
  for (const Case& c : cases) {
    const uint32_t n = c.patches(), tokens = c.tokens();
    std::printf("%s: %u x %u pixels, grid %u x %u patches, %u tokens\n", c.name.c_str(), c.width, c.height, c.h, c.w,
                tokens);
    const std::vector<uint16_t> patches = read_raw<uint16_t>(c.dir / "patches.bf16");
    CHECK_EQ(patches.size(), size_t(n) * d.patch_dim());
    CHECK(vision::muse_patch_grid(c.height, c.width, cfg) == (vision::PatchGrid{c.t, c.h, c.w}));
    if (c.computed) {   // the pixels: the case's picture through the engine's preprocess
      vision::Image im{c.width, c.height, read_raw<uint8_t>(c.dir / "rgb.u8")};
      CHECK_EQ(im.rgb.size(), size_t(c.width) * c.height * 3);
      const vision::Patches mine = vision::preprocess_muse(im, cfg);
      size_t differ = 0;
      const bool grid_ok = mine.grid_t == c.t && mine.grid_h == c.h && mine.grid_w == c.w;
      if (grid_ok)
        for (size_t i = 0; i < patches.size(); ++i) differ += mine.bf16[i] != patches[i];
      const bool pixels_ok = grid_ok && differ == 0;
      std::printf("  pixels: grid %u x %u, %zu of %zu patch values differ from the processor's  %s\n", mine.grid_h,
                  mine.grid_w, differ, patches.size(), pixels_ok ? "ok" : "**DIFFERENT**");
      ok &= pixels_ok;
    }

    std::vector<uint16_t> out(size_t(tokens) * d.text_hidden), again(out.size());
    rv::MuseTower::Stages stages;
    tower.capture(&stages);
    tower.encode(patches.data(), c.t, c.h, c.w, out.data());
    tower.capture(nullptr);
    const double first_ms = tower.last_ms();
    tower.encode(patches.data(), c.t, c.h, c.w, again.data());
    std::printf("  encode %.1f ms with its stages read back, %.1f ms second\n", first_ms, tower.last_ms());
    ok &= judge(c.dir, "embed", stages.embed, n, d.hidden, {3e-5, 1e-4});
    ok &= judge(c.dir, "block0", stages.block0, n, d.hidden, {3e-5, 1.2e-4});
    constexpr Bar kMidBars[4] = {{1e-4, 3.5e-4}, {3e-4, 1e-2}, {2.7e-2, 0.38, true}, {7.4e-2, 0.75, true}};
    for (uint32_t i = 0; i < 4; ++i)
      ok &= judge(c.dir, "block" + std::to_string(stages.kMid[i]), stages.mid[i], n, d.hidden, kMidBars[i]);
    ok &= judge(c.dir, "last", stages.last, n, d.hidden, {9.7e-3, 1.11, true});
    ok &= judge(c.dir, "tower", stages.tower, tokens, d.out_hidden, {0.42, 1.00, true});
    CHECK(fs::exists(c.dir / "out.f32"));
    ok &= judge(c.dir, "out", out, tokens, d.text_hidden, {0.18, 0.70, true});
    if (write) {
      std::ofstream f(c.dir / "out.card", std::ios::binary);
      f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size() * 2));
      CHECK(f.good());
    }
    const bool same = std::memcmp(out.data(), again.data(), out.size() * 2) == 0;
    std::printf("  second encode bitwise the first: %s\n", same ? "yes" : "**NO**");
    ok &= same;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
