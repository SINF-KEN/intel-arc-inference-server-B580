// host only: server/images.h - an encoded prompt with its images expanded, against transformers' own layout. The cases
// of tests/server/qwen4_mrope_cases.json (tools/oracle/qwen4_mrope_fixture.py: Qwen4MoeModel.get_rope_index over
// prompts with no image, one, a tall one, two, one first and a screenshot-sized one) give the expanded ids, the three
// positions of every token and the rope delta; the axis each of the 32 rotary frequencies takes is the fixture's too
// (checked here against the rule the kernels follow: H at i % 3 == 1 below 33, W at i % 3 == 2 below 30, else T).
// Then: the keys (each image's tokens ids from its digest, bit 31 set; the text as it is; the 8 keys before each image
// XORed with 31 bits each of the sha256 of its digest), the rows (each image's features at its first token), the same
// image in the same place keyed alike and another apart from 8 positions before it, two one-token images whose digests
// differ only in the last byte keyed apart at each of those 8 positions, and a prompt whose pads are not one an image
// refused; then Inkling 2 Mini's expansion (expand_inkling_images: the grid's merged tokens in the ordinary positions,
// rows and keys, no positions) and Muse Glimmer 1.5's (the same between its two image markers).
//
// usage: images_test <repo root>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "server/images.h"
#include "server/sha256.h"

namespace {

constexpr uint32_t kPad = 248056, kStart = 248053, kEnd = 248054;

// a made-up image of a grid: features [tokens][4] filled with the image's number, the digest its number too
server::VisionIface::Image image(uint32_t t, uint32_t h, uint32_t w, uint8_t n) {
  server::VisionIface::Image im;
  im.grid_t = t;
  im.grid_h = h;
  im.grid_w = w;
  im.digest.fill(n);
  im.features = std::make_shared<const std::vector<uint16_t>>(size_t(t) * h * w / 4 * 4, uint16_t(n));
  return im;
}

// `keys` with the window of each image (its first token, its digest) applied: the 8 keys before it (the first 8 when
// it starts sooner) XORed with the words of the sha256 of its digest, bit 31 set
std::vector<uint32_t> windowed(std::vector<uint32_t> keys,
                               const std::vector<std::pair<uint32_t, std::array<uint8_t, 32>>>& images) {
  for (const auto& [at, digest] : images) {
    const std::array<uint8_t, 32> m = server::sha256(digest.data(), digest.size());
    const size_t from = at >= 8 ? at - 8 : 0;
    for (size_t p = from; p < std::min(keys.size(), from + 8); ++p) {
      const uint8_t* w = m.data() + 4 * (p - from);
      const uint32_t word = uint32_t(w[0]) << 24 | uint32_t(w[1]) << 16 | uint32_t(w[2]) << 8 | w[3];
      keys[p] ^= 0x80000000u | (word & 0x7fffffffu);
    }
  }
  return keys;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: images_test <repo root>\n");
    return 2;
  }
  std::ifstream file(std::string(argv[1]) + "/tests/server/qwen4_mrope_cases.json");
  CHECK(file.good());
  std::stringstream text;
  text << file.rdbuf();
  const nlohmann::json fixture = nlohmann::json::parse(text.str());
  const uint32_t merge = fixture.at("merge").get<uint32_t>();
  CHECK_EQ(merge, 2U);

  // the frequency axes
  const std::vector<int> axes = fixture.at("axes").get<std::vector<int>>();
  CHECK_EQ(axes.size(), size_t(32));
  for (int i = 0; i < 32; ++i) CHECK_EQ(axes[i], i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0);

  size_t checked = 0;
  for (const nlohmann::json& c : fixture.at("cases")) {
    const std::vector<uint32_t> expanded = c.at("ids").get<std::vector<uint32_t>>();
    std::vector<server::VisionIface::Image> images;
    for (const nlohmann::json& g : c.at("grids"))
      images.push_back(image(g[0], g[1], g[2], uint8_t(images.size() + 1)));
    // the prompt as the chat format writes it: one pad an image
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < expanded.size(); ++i)
      if (expanded[i] != kPad || i == 0 || expanded[i - 1] != kPad) ids.push_back(expanded[i]);
    const server::ImagePrompt p = server::expand_images(ids, images, kPad, merge);
    CHECK(p.ids == expanded);
    const auto pos = c.at("pos").get<std::vector<std::vector<uint32_t>>>();
    CHECK_EQ(p.media->pos.size(), expanded.size());
    for (size_t i = 0; i < expanded.size(); ++i)
      for (int a = 0; a < 3; ++a)
        if (p.media->pos[i][a] != pos[a][i]) {
          std::fprintf(stderr, "%s: token %zu axis %d at %u, transformers' %u\n",
                       c.at("name").get<std::string>().c_str(), i, a, p.media->pos[i][a], pos[a][i]);
          return 1;
        }
    CHECK_EQ(p.media->shift, c.at("delta").get<int32_t>());
    // keys and rows
    CHECK_EQ(p.media->rows.size(), images.size());
    std::vector<uint32_t> keys;
    std::vector<std::pair<uint32_t, std::array<uint8_t, 32>>> at;
    for (size_t i = 0; i < p.ids.size(); ++i) {
      if (p.ids[i] != kPad) {
        keys.push_back(p.ids[i]);
        continue;
      }
      if (i == 0 || p.ids[i - 1] != kPad) {
        const size_t k = at.size();
        CHECK_EQ(p.media->rows[k].at, uint32_t(i));
        CHECK(p.media->rows[k].held == images[k].features);   // shared, not copied
        at.push_back({uint32_t(i), images[k].digest});
      }
      const uint32_t n = uint32_t(at.size());   // the image's number fills its digest
      keys.push_back(0x80000000u | (n << 24 | n << 16 | n << 8 | n));
    }
    CHECK_EQ(at.size(), images.size());
    CHECK(p.keys == windowed(keys, at));
    ++checked;
  }

  // the same image in the same place: keyed alike; another one apart from the 8 positions before it on
  {
    const std::vector<uint32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, kStart, kPad, kEnd, 11};
    const server::ImagePrompt a = server::expand_images(ids, {image(1, 4, 4, 7)}, kPad, merge);
    const server::ImagePrompt same = server::expand_images(ids, {image(1, 4, 4, 7)}, kPad, merge);
    const server::ImagePrompt other = server::expand_images(ids, {image(1, 4, 4, 9)}, kPad, merge);
    CHECK(a.keys == same.keys);
    CHECK(std::equal(a.keys.begin(), a.keys.begin() + 3, other.keys.begin()));
    for (size_t i = 3; i < a.keys.size() - 2; ++i) CHECK(a.keys[i] != other.keys[i]);
  }
  // one-token images whose digests are equal but for their last byte: the image's own key (its digest's first word)
  // is the same, and each of the 8 keys before it tells them apart
  {
    server::VisionIface::Image b = image(1, 2, 2, 7);
    b.digest[31] = 8;
    const std::vector<uint32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, kStart, kPad, kEnd, 11};
    const server::ImagePrompt pa = server::expand_images(ids, {image(1, 2, 2, 7)}, kPad, merge);
    const server::ImagePrompt pb = server::expand_images(ids, {b}, kPad, merge);
    CHECK(std::equal(pa.keys.begin(), pa.keys.begin() + 3, pb.keys.begin()));
    for (size_t i = 3; i < 11; ++i) CHECK(pa.keys[i] != pb.keys[i] && (pa.keys[i] & 0x80000000u) != 0);
    CHECK(pa.keys[11] == pb.keys[11] && pa.keys[12] == pb.keys[12]);
  }
  // pads and images that do not pair up
  for (const size_t n : {size_t(0), size_t(2)}) {
    bool refused = false;
    try {
      (void)server::expand_images({1, kStart, kPad, kEnd},
                                  std::vector<server::VisionIface::Image>(n, image(1, 2, 2, 1)), kPad, merge);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
  }
  // Inkling 2 Mini: <|content_image|><|unused_200054|><|end_message|> an image part; the pad becomes the image's
  // t * h * w / merge^2 tokens in the ordinary positions - no positions, rows at the first token, keys as above
  {
    constexpr uint32_t kInkPad = 200054, kInkImage = 200005, kInkEnd = 200010, kUser = 200000;
    const std::vector<uint32_t> ids = {7, kUser, kInkImage, kInkPad, kInkEnd, 8, kUser, kInkImage, kInkPad, kInkEnd, 9};
    const server::ImagePrompt p =
        server::expand_inkling_images(ids, {image(1, 6, 4, 3), image(1, 4, 4, 5)}, kInkPad, merge);
    // 6 x 4 merged by 2: 3 x 2 = 6 tokens; 4 x 4: 4
    CHECK_EQ(p.ids.size(), ids.size() - 2 + 6 + 4);
    CHECK_EQ(p.keys.size(), p.ids.size());
    CHECK(p.media->pos.empty());
    CHECK_EQ(p.media->shift, 0);
    CHECK_EQ(p.media->rows.size(), size_t(2));
    CHECK_EQ(p.media->rows[0].at, 3u);
    CHECK_EQ(p.media->rows[1].at, 13u);   // after the first image's tokens, its end, text, a user token, the marker
    CHECK(std::ranges::equal(p.media->rows[0].bf16, *image(1, 6, 4, 3).features));
    std::vector<uint32_t> keys;
    for (size_t i = 0; i < p.ids.size(); ++i) {
      const uint32_t n = i < 3 + 6 ? 3 : 5;   // the image's number fills its digest
      keys.push_back(p.ids[i] != kInkPad ? p.ids[i] : 0x80000000u | (n << 24 | n << 16 | n << 8 | n));
    }
    CHECK(p.keys == windowed(keys, {{3, image(1, 6, 4, 3).digest}, {13, image(1, 4, 4, 5).digest}}));
    CHECK(p.ids[3 + 6] == kInkEnd && p.ids[p.media->rows[1].at - 1] == kInkImage);
    // the same digest keys alike (a cache restore past an unchanged image); another digest apart
    const std::vector<uint32_t> text = {1, 2, 3, 4, 5, 6, 7, 8, 9, kInkPad, 10};
    const server::ImagePrompt same = server::expand_inkling_images(text, {image(1, 4, 4, 3)}, kInkPad, merge);
    const server::ImagePrompt again = server::expand_inkling_images(text, {image(1, 4, 4, 3)}, kInkPad, merge);
    const server::ImagePrompt other = server::expand_inkling_images(text, {image(1, 4, 4, 4)}, kInkPad, merge);
    CHECK(same.keys == again.keys);
    CHECK(same.keys[0] == other.keys[0] && same.keys[1] != other.keys[1] && same.keys.back() == other.keys.back());
    // an image of 8 tokens or more carries every word of its digest: token j's key is the word j % 8 (tokens 8 to 15,
    // past the window over the prompt's first 8)
    server::VisionIface::Image wide = image(1, 8, 8, 1);
    for (uint8_t i = 0; i < 32; ++i) wide.digest[i] = i;
    const server::ImagePrompt w = server::expand_inkling_images({kInkPad}, {wide}, kInkPad, merge);
    CHECK_EQ(w.ids.size(), size_t(16));
    CHECK_EQ(w.keys[8], 0x80000000u | 0x00010203u);
    CHECK_EQ(w.keys[15], 0x80000000u | 0x1c1d1e1fu);
    std::vector<uint32_t> words;
    for (uint32_t j = 0; j < 16; ++j) words.push_back(w.keys[8 + j % 8]);
    CHECK(w.keys == windowed(words, {{0, wide.digest}}));
    for (const size_t n : {size_t(0), size_t(2)}) {
      bool refused = false;
      try {
        (void)server::expand_inkling_images({1, kInkImage, kInkPad, kInkEnd},
                                            std::vector<server::VisionIface::Image>(n, image(1, 2, 2, 1)), kInkPad,
                                            merge);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      CHECK(refused);
    }
    ++checked;
  }
  // Muse Glimmer 1.5: one <|patch|> an image part; the pad becomes <|image_start|>, the image's t * h * w / merge^2
  // tokens and <|image_end|> (MuseGlimmerProcessor.replace_image_token) - the markers text ids and keys, the rows at
  // the first token after the start marker, the key window over the 8 keys before it (the start marker's among them)
  {
    constexpr uint32_t kPatch = 200092, kImageStart = 200080, kImageEnd = 200081;
    const std::pair<uint32_t, uint32_t> wrap{kImageStart, kImageEnd};
    const std::vector<uint32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, kPatch, 10, kPatch, 11};
    const std::vector<server::VisionIface::Image> images = {image(1, 6, 4, 3), image(1, 4, 4, 5)};
    const server::ImagePrompt p = server::expand_inkling_images(ids, images, kPatch, merge, wrap);
    std::vector<uint32_t> want = {1, 2, 3, 4, 5, 6, 7, 8, 9, kImageStart};
    want.insert(want.end(), 6, kPatch);
    want.insert(want.end(), {kImageEnd, 10, kImageStart});
    want.insert(want.end(), 4, kPatch);
    want.insert(want.end(), {kImageEnd, 11});
    CHECK(p.ids == want);
    CHECK(p.ids == server::expand_pads(ids, {6, 4}, kPatch, wrap));   // /tokenize's, from the headers
    CHECK(p.media->pos.empty());
    CHECK_EQ(p.media->shift, 0);
    CHECK_EQ(p.media->rows.size(), size_t(2));
    CHECK_EQ(p.media->rows[0].at, 10u);
    CHECK_EQ(p.media->rows[1].at, 19u);
    CHECK(std::ranges::equal(p.media->rows[0].bf16, *images[0].features));
    CHECK(std::ranges::equal(p.media->rows[1].bf16, *images[1].features));
    std::vector<uint32_t> keys;
    for (size_t i = 0; i < p.ids.size(); ++i) {
      const uint32_t n = i < 16 ? 3 : 5;
      keys.push_back(p.ids[i] != kPatch ? p.ids[i] : 0x80000000u | (n << 24 | n << 16 | n << 8 | n));
    }
    CHECK(p.keys == windowed(keys, {{10, images[0].digest}, {19, images[1].digest}}));
    // two pictures of one size in the same place: the same ids, keys apart from 8 positions before the first token
    const server::ImagePrompt a = server::expand_inkling_images(ids, {image(1, 6, 4, 3), image(1, 4, 4, 5)}, kPatch, merge, wrap);
    const server::ImagePrompt b = server::expand_inkling_images(ids, {image(1, 6, 4, 4), image(1, 4, 4, 5)}, kPatch, merge, wrap);
    CHECK(a.ids == b.ids && a.keys == p.keys);
    CHECK(a.keys[0] == b.keys[0] && a.keys[1] == b.keys[1]);
    for (size_t i = 2; i < 16; ++i) CHECK(a.keys[i] != b.keys[i]);   // the window (2 to 9) and the image's 6 tokens
    CHECK(a.keys[16] == b.keys[16]);                                  // <|image_end|>
    ++checked;
  }
  std::printf("images_test: %zu prompts laid out as transformers lays them out\n", checked);
  return 0;
}
