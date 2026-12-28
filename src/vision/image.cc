#include "vision/image.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "common/bf16.h"
#include "common/json.h"
#include "common/parallel_for.h"
#include "server/export_digest.h"
#include "server/sha256.h"

// Only the formats decode_image accepts, and no file or float-image code.
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include <dlfcn.h>

namespace vision {
namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument(what); }

void identity_u32(std::string& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(char((v >> (8 * i)) & 0xff));
}

void identity_float(std::string& out, float v) {
  static_assert(sizeof(float) == sizeof(uint32_t));
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  identity_u32(out, bits);
}

// ---------------------------------------------------------------- libwebp, opened at run time

// libwebp 1.x's decoder ABI (webp/decode.h, WEBP_DECODER_ABI_VERSION 0x0209), declared here so the build needs no
// libwebp headers: the calls decode_image makes, looked up in libwebp.so.7 at their first use.
struct WebPFeatures {
  int width, height, has_alpha, has_animation, format;   // format: 0 mixed, 1 lossy, 2 lossless
  uint32_t pad[5];
};
struct WebP {
  int (*get_features)(const uint8_t*, size_t, WebPFeatures*, int) = nullptr;   // WebPGetFeaturesInternal; 0: OK
  uint8_t* (*decode_rgb_into)(const uint8_t*, size_t, uint8_t*, size_t, int) = nullptr;   // WebPDecodeRGBInto
  uint8_t* (*decode_rgba_into)(const uint8_t*, size_t, uint8_t*, size_t, int) = nullptr;   // WebPDecodeRGBAInto
};
constexpr int kWebPDecoderAbi = 0x0209;

const WebP& webp() {
  static const WebP lib = [] {
    WebP w;
    void* h = dlopen("libwebp.so.7", RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) return w;
    w.get_features = reinterpret_cast<decltype(w.get_features)>(dlsym(h, "WebPGetFeaturesInternal"));
    w.decode_rgb_into = reinterpret_cast<decltype(w.decode_rgb_into)>(dlsym(h, "WebPDecodeRGBInto"));
    w.decode_rgba_into = reinterpret_cast<decltype(w.decode_rgba_into)>(dlsym(h, "WebPDecodeRGBAInto"));
    if (w.get_features == nullptr || w.decode_rgb_into == nullptr || w.decode_rgba_into == nullptr) w = WebP{};
    return w;
  }();
  return lib;
}

const WebP& webp_or_refuse() {
  if (webp().get_features == nullptr)
    refuse("WebP image cannot be decoded: libwebp7 (libwebp.so.7) is not installed on the server; send the image as "
           "PNG or JPEG, or install libwebp7 there");
  return webp();
}

// ---------------------------------------------------------------- preprocessor_config.json

const common::json::Value& field(const common::json::Value& obj, const char* key, const std::string& path) {
  const auto* v = obj.find(key);
  if (!v) throw std::runtime_error(path + ": field \"" + key + "\" is missing");
  return *v;
}

uint32_t uint_field(const common::json::Value& obj, const char* key, const std::string& path) {
  const common::json::Value& v = field(obj, key, path);
  if (!v.is_number() || v.num() < 1 || v.num() > 4294967295.0 || v.num() != std::floor(v.num()))
    throw std::runtime_error(path + ": field \"" + key + "\" must be a positive integer");
  return uint32_t(v.num());
}

// ---------------------------------------------------------------- base64

int base64_value(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  return c == '+' ? 62 : c == '/' ? 63 : -1;
}

// ---------------------------------------------------------------- container sniffing

enum class Format { Png, Jpeg, Gif, Bmp, Webp };

bool starts_with(std::span<const uint8_t> b, std::string_view magic) {
  return b.size() >= magic.size() && std::memcmp(b.data(), magic.data(), magic.size()) == 0;
}

// The format name for the refusal message, or the format to decode.
Format sniff(std::span<const uint8_t> b) {
  if (starts_with(b, "\x89PNG\r\n\x1a\n")) return Format::Png;
  if (starts_with(b, "\xff\xd8\xff")) return Format::Jpeg;
  if (starts_with(b, "GIF87a") || starts_with(b, "GIF89a")) return Format::Gif;
  if (starts_with(b, "BM")) return Format::Bmp;
  if (b.size() >= 12 && starts_with(b, "RIFF") && std::memcmp(b.data() + 8, "WEBP", 4) == 0) return Format::Webp;
  const char* name = "an unrecognised format";
  if (starts_with(b, std::string_view("II*\0", 4)) || starts_with(b, std::string_view("MM\0*", 4))) name = "TIFF";
  else if (b.size() >= 12 && std::memcmp(b.data() + 4, "ftyp", 4) == 0) name = "AVIF/HEIC";
  else if (starts_with(b, "8BPS")) name = "PSD";
  else if (starts_with(b, "%PDF")) name = "PDF";
  else if (starts_with(b, std::string_view("\0\0\1\0", 4))) name = "ICO";
  else if (starts_with(b, "<svg") || starts_with(b, "<?xml")) name = "SVG";
  refuse(std::string("image format is ") + name +
         ", which this server cannot decode: send the image as PNG, JPEG, WebP, GIF or BMP");
}

// A file cannot hold more pixels per byte than its format's densest coding: deflate's 1032:1 on a 1-bit pixel for PNG,
// 64 pixels per bit of Huffman code for JPEG, one LZW code of 12 bits per 4094 pixels for GIF, uncompressed BMP. A
// header that claims more is refused before the decoder allocates the picture it describes. WebP has no such bound (a
// lossless prefix code of one symbol takes no bits), so only the megapixel limit applies to it.
uint64_t max_pixels_per_byte(Format f) {
  switch (f) {
    case Format::Png: return 8256;
    case Format::Jpeg: return 512;
    case Format::Gif: return 2730;
    case Format::Bmp: return 8;
    case Format::Webp: return max_decoded_pixels;
  }
  return 0;
}

uint32_t be16(const uint8_t* p) { return uint32_t(p[0]) << 8 | p[1]; }
uint32_t be32(const uint8_t* p) { return be16(p) << 16 | be16(p + 2); }
uint32_t le32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

// The orientation in a TIFF stream (EXIF's body): IFD0's tag 0x0112, 0 when absent or unreadable.
int tiff_orientation(const uint8_t* p, size_t n) {
  if (n < 8) return 0;
  const bool big = p[0] == 'M';
  if (!big && p[0] != 'I') return 0;
  auto u16 = [&](size_t o) { return big ? be16(p + o) : uint32_t(p[o]) | uint32_t(p[o + 1]) << 8; };
  auto u32 = [&](size_t o) { return big ? be32(p + o) : u16(o) | u16(o + 2) << 16; };
  if (u16(2) != 42) return 0;
  const uint64_t ifd = u32(4);
  if (ifd + 2 > n) return 0;
  const uint32_t entries = u16(ifd);
  for (uint32_t i = 0; i < entries; ++i) {
    const uint64_t e = ifd + 2 + 12ull * i;
    if (e + 12 > n) return 0;
    if (u16(e) == 0x0112 && u16(e + 2) == 3 && u32(e + 4) == 1) return int(u16(e + 8));
  }
  return 0;
}

// Calls fn(type, body, length) for each chunk of a PNG up to IEND or until fn returns false.
template <class Fn>
void each_png_chunk(std::span<const uint8_t> b, Fn fn) {
  for (size_t o = 8; o + 12 <= b.size();) {
    const size_t len = be32(&b[o]);
    if (len > b.size() - o - 12) return;
    const std::string_view type(reinterpret_cast<const char*>(&b[o + 4]), 4);
    if (!fn(type, &b[o + 8], len) || type == "IEND") return;
    o += 12 + len;
  }
}

// What PIL's getexif() finds: the first APP1 "Exif" segment of a JPEG, the eXIf chunk of a PNG, the EXIF chunk of a
// WebP (whose "Exif\0\0" prefix, when a writer keeps it, PIL skips).
int exif_orientation(Format f, std::span<const uint8_t> b) {
  if (f == Format::Jpeg) {
    for (size_t o = 2; o + 4 <= b.size() && b[o] == 0xff;) {
      const uint8_t marker = b[o + 1];
      if (marker == 0xff) { ++o; continue; }
      if (marker == 0xda || marker == 0xd9) break;
      const size_t len = be16(&b[o + 2]);
      if (len < 2 || o + 2 + len > b.size()) break;
      if (marker == 0xe1 && len >= 8 && std::memcmp(&b[o + 4], "Exif\0", 5) == 0)
        return tiff_orientation(&b[o + 10], len - 8);
      o += 2 + len;
    }
  } else if (f == Format::Png) {
    int orientation = 0;
    each_png_chunk(b, [&](std::string_view type, const uint8_t* body, size_t len) {
      if (type == "eXIf") orientation = tiff_orientation(body, len);
      return type != "eXIf";
    });
    return orientation;
  } else if (f == Format::Webp) {
    for (size_t o = 12; o + 8 <= b.size();) {
      const size_t len = le32(&b[o + 4]);
      if (len > b.size() - o - 8) break;
      if (std::memcmp(&b[o], "EXIF", 4) == 0) {
        const size_t skip = len >= 6 && std::memcmp(&b[o + 8], "Exif\0\0", 6) == 0 ? 6 : 0;
        return tiff_orientation(&b[o + 8 + skip], len - skip);
      }
      o += 8 + len + (len & 1);
    }
  }
  return 0;
}

// The colour PIL treats as transparent in the picture load_image returns. load_image's convert("RGB") drops an alpha channel,
// but keeps a transparency key (PNG gray and RGB tRNS, a PNG palette whose tRNS is one 0 among 255s, a GIF's transparent
// index) as an RGB colour, and the processor's own convert_to_rgb then paints the pixels of exactly that colour white.
// PIL compares the key's low byte with the 8-bit pixel; gray of 1 and 16 bits and every other tRNS form carry no key.
std::optional<std::array<uint8_t, 3>> transparency_key(Format f, std::span<const uint8_t> b) {
  if (f == Format::Png) {
    const int depth = b[24], color = b[25];
    std::optional<std::array<uint8_t, 3>> key;
    std::vector<uint8_t> palette;
    each_png_chunk(b, [&](std::string_view type, const uint8_t* body, size_t len) {
      if (type == "PLTE") palette.assign(body, body + len);
      if (type != "tRNS") return true;
      if (color == 0 && len == 2 && depth != 1 && depth != 16) key = {body[1], body[1], body[1]};
      if (color == 2 && len == 6) key = {body[1], body[3], body[5]};
      if (color == 3) {
        const size_t zero = std::find(body, body + len, uint8_t(0)) - body;
        if (zero < len && std::count(body, body + len, uint8_t(0)) == 1 && 3 * zero + 3 <= palette.size())
          key = {palette[3 * zero], palette[3 * zero + 1], palette[3 * zero + 2]};
      }
      return true;
    });
    return key;
  }
  if (f != Format::Gif || b.size() < 13) return std::nullopt;
  // Header, logical screen descriptor and global colour table, then blocks up to the first image: the last graphic control
  // extension before it names the transparent index.
  const uint8_t* global = b[10] & 0x80 ? &b[13] : nullptr;
  const size_t global_size = global ? 3u << ((b[10] & 7) + 1) : 0;
  size_t o = 13 + global_size;
  int transparent = -1;
  while (o + 1 < b.size() && b[o] != 0x2c) {
    if (b[o] != 0x21) return std::nullopt;
    if (b[o + 1] == 0xf9 && o + 7 <= b.size() && b[o + 2] == 4 && (b[o + 3] & 1)) transparent = b[o + 6];
    for (o += 2; o < b.size() && b[o] != 0; o += 1 + b[o]) {}
    ++o;
  }
  if (transparent < 0 || o + 10 > b.size()) return std::nullopt;
  const uint8_t* table = global;
  size_t table_size = global_size;
  if (b[o + 9] & 0x80) {
    table = &b[o + 10];
    table_size = 3u << ((b[o + 9] & 7) + 1);
    if (o + 10 + table_size > b.size()) return std::nullopt;
  }
  if (!table || 3u * transparent + 3 > table_size) return std::nullopt;
  return std::array<uint8_t, 3>{table[3 * transparent], table[3 * transparent + 1], table[3 * transparent + 2]};
}

// Whether a GIF's first image is whole: its data sub-blocks end with their terminator inside the file. stb's GIF decoder
// leaves the rows a cut-off file lacks as they were and succeeds; PIL refuses such a file.
bool gif_first_frame_whole(std::span<const uint8_t> b) {
  if (b.size() < 13) return false;
  size_t o = 13 + (b[10] & 0x80 ? 3u << ((b[10] & 7) + 1) : 0);
  while (o < b.size() && b[o] == 0x21) {   // extensions before the image: label, then sub-blocks
    for (o += 2; o < b.size() && b[o] != 0; o += 1 + b[o]) {}
    ++o;
  }
  if (o + 10 > b.size() || b[o] != 0x2c) return false;
  o += 10 + (b[o + 9] & 0x80 ? 3u << ((b[o + 9] & 7) + 1) : 0) + 1;   // descriptor, local table, LZW code size
  for (; o < b.size() && b[o] != 0; o += 1 + b[o]) {}
  return o < b.size();
}

// ImageOps.exif_transpose for the orientations 2..8 (PIL's Transpose methods).
void apply_orientation(Image& im, int orientation) {
  if (orientation < 2 || orientation > 8) return;
  const uint32_t w = im.width, h = im.height;
  const bool swap = orientation >= 5;
  Image out{swap ? h : w, swap ? w : h, std::vector<uint8_t>(im.rgb.size())};
  for (uint32_t y = 0; y < out.height; ++y)
    for (uint32_t x = 0; x < out.width; ++x) {
      uint32_t sx, sy;
      switch (orientation) {
        case 2: sx = w - 1 - x; sy = y; break;          // FLIP_LEFT_RIGHT
        case 3: sx = w - 1 - x; sy = h - 1 - y; break;  // ROTATE_180
        case 4: sx = x; sy = h - 1 - y; break;          // FLIP_TOP_BOTTOM
        case 5: sx = y; sy = x; break;                  // TRANSPOSE
        case 6: sx = y; sy = h - 1 - x; break;          // ROTATE_270
        case 7: sx = w - 1 - y; sy = h - 1 - x; break;  // TRANSVERSE
        default: sx = w - 1 - y; sy = x; break;         // 8: ROTATE_90
      }
      std::memcpy(&out.rgb[3 * (size_t(y) * out.width + x)], &im.rgb[3 * (size_t(sy) * w + sx)], 3);
    }
  im = std::move(out);
}

struct StbiFree {
  void operator()(void* p) const { stbi_image_free(p); }
};

const char* const format_names[] = {"PNG", "JPEG", "GIF", "BMP", "WebP"};

// What the file's header says: its format, the picture's size as stored (before the orientation) and its EXIF
// orientation, with every refusal that needs no decode.
struct Header {
  Format format;
  uint32_t width, height;
  int orientation;
  bool rgba;       // PIL opens it as RGBA: a PNG of colour and alpha, or 16-bit gray and alpha; a WebP with alpha
  uint64_t peak;   // ImageInfo::peak_bytes
};

// The host bytes decode_picture holds at its peak, from what the header says: the largest set of buffers alive at once
// in each step of the decoder (stb_image's PNG, JPEG, GIF and BMP paths, libwebp's), then the picture copied out of the
// decoder's buffer and the EXIF orientation's copy. In bytes a pixel of the stored picture (w x h):
//   PNG   the inflated stream (channels x bytes a sample, plus a filter byte a row) beside the unfiltered picture (one
//         channel more with a tRNS chunk; interlaced: and the largest pass, half the picture) and a palette's
//         expansion to 3 bytes, then the conversion to 3 channels and a 16-bit picture's to 8 bits
//   JPEG  every component's plane at its sampling (MCU-padded), a progressive file's coefficients (2 bytes a sample)
//         beside them, and the 3-byte output
//   GIF   the 4-byte frame and its conversion to 3 bytes
//   RGBA  (Header::rgba) the 4-byte picture, not 3, beside the 3-byte one it is composited into
//   BMP   the 3-byte output
//   WebP  the output, decoded in place, and libwebp's rows; a lossless stream's 4-byte ARGB picture or a lossy one's
//         alpha plane (decoded as a lossless stream) beside it
// The input bytes and their base64 are the caller's, but stb's copy of the compressed data is counted.
uint64_t decode_peak(Format format, std::span<const uint8_t> b, uint32_t w, uint32_t h, int orientation, bool rgba,
                     const WebPFeatures& webp_features) {
  const uint64_t px = uint64_t(w) * h;
  // stb's 3-byte picture beside its copy into Image (libwebp decodes into Image itself), or an RGBA picture's 4 bytes
  // beside the 3 it is composited into, and apply_orientation's copy beside the picture; the compressed data stb copies
  // out of the file, and its tables
  const uint64_t req = rgba ? 4 : 3;
  uint64_t peak = rgba ? 7 * px : format == Format::Webp ? 3 * px : 6 * px;
  const auto step = [&](uint64_t bytes) { peak = std::max(peak, bytes); };
  if (orientation >= 2 && orientation <= 8) step(6 * px);
  switch (format) {
    case Format::Png: {
      const uint32_t depth = b[24], color = b[25];
      const uint32_t n = color == 2 ? 3 : color == 4 ? 2 : color == 6 ? 4 : 1;   // gray and palette: 1
      const uint64_t sample = depth == 16 ? 2 : 1;
      bool trns = false;
      each_png_chunk(b, [&](std::string_view type, const uint8_t*, size_t) {
        trns = trns || type == "tRNS";
        return type != "IDAT";
      });
      const uint64_t raw = (uint64_t(w) * n * depth + 7) / 8 * h + h;
      const uint64_t out_n = color == 3 ? 1 : n + (trns ? 1 : 0);
      const uint64_t out = out_n * sample * px;
      step(raw + out + (b[28] ? out / 2 : 0));
      if (color == 3) {   // the indices expanded straight to 3 channels, the inflated stream still held
        step(raw + out + 3 * px);
        break;
      }
      if (out_n != req) step(out + req * sample * px);   // the conversion to 3 (4) channels, at its sample size
      if (sample == 2) step(req * sample * px + req * px);   // 16 bits to 8
      break;
    }
    case Format::Jpeg: {
      // the frame header (SOF0..SOF2): each component's sampling factors; SOF2 is progressive
      uint32_t hmax = 1, vmax = 1;
      bool progressive = false;
      std::vector<std::pair<uint32_t, uint32_t>> comps;
      for (size_t o = 2; o + 4 <= b.size() && b[o] == 0xff;) {
        const uint8_t marker = b[o + 1];
        if (marker == 0xff) { ++o; continue; }
        if (marker == 0xda || marker == 0xd9) break;
        const size_t len = be16(&b[o + 2]);
        if (len < 2 || o + 2 + len > b.size()) break;
        if (marker >= 0xc0 && marker <= 0xc2 && len >= 8) {
          progressive = marker == 0xc2;
          for (size_t c = 0; c < b[o + 9] && o + 12 + 3 * c <= o + 2 + len; ++c) {
            const uint32_t hs = b[o + 11 + 3 * c] >> 4, vs = b[o + 11 + 3 * c] & 15;
            comps.emplace_back(hs, vs);
            hmax = std::max(hmax, hs);
            vmax = std::max(vmax, vs);
          }
          break;
        }
        o += 2 + len;
      }
      // stb's planes: each component's MCU-padded size (w2 x h2 of its samples)
      const uint64_t mcus_x = (w + 8 * hmax - 1) / (8 * hmax), mcus_y = (h + 8 * vmax - 1) / (8 * vmax);
      uint64_t planes = 0;
      for (const auto& [hs, vs] : comps) planes += (mcus_x * hs * 8) * (mcus_y * vs * 8);
      step(planes * (progressive ? 3 : 1) + 3 * px);
      break;
    }
    case Format::Gif:
      step(7 * px);
      break;
    case Format::Bmp:
      break;
    case Format::Webp:
      // the output and libwebp's rows; a lossless stream's 4-byte ARGB picture, or a lossy one's alpha plane, beside it
      step(req * px + (webp_features.format != 1 ? 4 * px : webp_features.has_alpha ? 3 * px : 0) + px / 4);
      break;
  }
  return peak + b.size() + (64 << 10);
}

Header read_header(std::span<const uint8_t> bytes) {
  const Format format = sniff(bytes);
  const std::string name = format_names[int(format)];
  if (bytes.size() > size_t(std::numeric_limits<int>::max()))
    refuse(name + " image is larger than 2 GiB");

  const auto too_big = [&](uint64_t width, uint64_t height) {
    refuse(name + " image is " + std::to_string(width) + "x" + std::to_string(height) + ", over the limit of " +
           std::to_string(max_decoded_pixels / 1'000'000) + " megapixels: send a smaller image");
  };
  int w = 0, h = 0, comp = 0;
  WebPFeatures features{};
  if (format == Format::Webp) {
    if (webp_or_refuse().get_features(bytes.data(), bytes.size(), &features, kWebPDecoderAbi) != 0)
      refuse("WebP image cannot be decoded: its header is truncated or corrupt");
    if (features.has_animation) refuse("WebP image is animated, which this server cannot decode: send a still image");
    w = features.width;
    h = features.height;
  } else if (!stbi_info_from_memory(bytes.data(), int(bytes.size()), &w, &h, &comp)) {
    // stb refuses a PNG whose decoded buffer would pass 1 GiB without saying that it is the size
    if (format == Format::Png && bytes.size() >= 24 && uint64_t(be32(&bytes[16])) * be32(&bytes[20]) > max_decoded_pixels)
      too_big(be32(&bytes[16]), be32(&bytes[20]));
    refuse(name + " image cannot be decoded: " + stbi_failure_reason());
  }
  if (w <= 0 || h <= 0) refuse(name + " image has no pixels");
  const uint64_t pixels = uint64_t(w) * uint64_t(h);
  if (pixels > max_decoded_pixels) too_big(uint64_t(w), uint64_t(h));
  if (pixels > max_pixels_per_byte(format) * bytes.size())
    refuse(name + " image claims " + std::to_string(w) + "x" + std::to_string(h) + " pixels but the file is only " +
           std::to_string(bytes.size()) + " bytes: it is truncated or corrupt");
  if (format == Format::Gif && !gif_first_frame_whole(bytes))
    refuse("GIF image is truncated: its first frame's data ends before the file does");
  // stb's JPEG decoder fills what is missing from a cut-off file with gray and succeeds; PIL refuses such a file.
  if (format == Format::Jpeg) {
    // Every ff da pair: a scan's start-of-scan marker, or bytes inside another segment's payload (the entropy-coded
    // data stuffs each ff with 00), so the count is never under the file's scans.
    size_t scans = 0;
    for (size_t i = 0; i + 1 < bytes.size(); ++i) scans += bytes[i] == 0xff && bytes[i + 1] == 0xda;
    if (scans > max_jpeg_scans)
      refuse("JPEG image has " + std::to_string(scans) + " scans, over the limit of " + std::to_string(max_jpeg_scans) +
             ": send a baseline JPEG or a progressive one of an encoder's usual 10 or so scans");
    size_t sos = 0;
    while (sos + 1 < bytes.size() && !(bytes[sos] == 0xff && bytes[sos + 1] == 0xda)) ++sos;
    bool eoi = false;
    for (size_t i = sos; i + 1 < bytes.size() && !eoi; ++i) eoi = bytes[i] == 0xff && bytes[i + 1] == 0xd9;
    if (!eoi) refuse("JPEG image is truncated: its data ends before the end-of-image marker");
  }
  const int orientation = exif_orientation(format, bytes);
  const bool rgba = format == Format::Png ? bytes[25] == 6 || (bytes[25] == 4 && bytes[24] == 16)
                    : format == Format::Webp && features.has_alpha;
  return {format, uint32_t(w), uint32_t(h), orientation, rgba,
          decode_peak(format, bytes, uint32_t(w), uint32_t(h), orientation, rgba, features)};
}

}  // namespace

ProcessorConfig processor_config(const std::string& snapshot_dir) {
  const std::string path = snapshot_dir + "/preprocessor_config.json";
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error(path + ": cannot read the image processor's configuration");
  std::stringstream text;
  text << in.rdbuf();
  const common::json::Value doc = common::json::parse(text.str());
  if (!doc.is_object()) throw std::runtime_error(path + ": expected a JSON object");

  const auto* type = doc.find("image_processor_type");
  if (!type || !type->is_string() ||
      (type->str() != "Qwen2VLImageProcessorFast" && type->str() != "Qwen2VLImageProcessor"))
    throw std::runtime_error(path + ": field \"image_processor_type\" must be Qwen2VLImageProcessorFast (the only image "
                                    "processor this server implements)");
  // The steps the preprocess always runs: a config that turns one off would be served wrongly.
  for (const char* step : {"do_resize", "do_rescale", "do_normalize", "do_convert_rgb"})
    if (const auto* v = doc.find(step); v && !(v->is_bool() && v->boolean()))
      throw std::runtime_error(path + ": field \"" + step + "\" is off, which this server does not implement");
  if (const auto* v = doc.find("resample"); v && !(v->is_number() && v->num() == 3))
    throw std::runtime_error(path + ": field \"resample\" must be 3 (bicubic), the only resampling this server implements");
  if (const auto* v = doc.find("rescale_factor"); v && !(v->is_number() && v->num() == 1.0 / 255.0))
    throw std::runtime_error(path + ": field \"rescale_factor\" must be 1/255");

  ProcessorConfig cfg;
  const auto& size = field(doc, "size", path);
  if (!size.is_object()) throw std::runtime_error(path + ": field \"size\" must be an object");
  cfg.min_pixels = uint_field(size, "shortest_edge", path + " size");
  cfg.max_pixels = uint_field(size, "longest_edge", path + " size");
  cfg.patch = uint_field(doc, "patch_size", path);
  cfg.temporal_patch = uint_field(doc, "temporal_patch_size", path);
  cfg.merge = uint_field(doc, "merge_size", path);
  for (const char* key : {"image_mean", "image_std"}) {
    const auto& v = field(doc, key, path);
    if (!v.is_array() || v.arr().size() != 3)
      throw std::runtime_error(path + ": field \"" + key + "\" must be three numbers");
    for (size_t c = 0; c < 3; ++c) {
      if (!v.arr()[c].is_number()) throw std::runtime_error(path + ": field \"" + key + "\" must be three numbers");
      (key[6] == 'm' ? cfg.mean : cfg.std)[c] = float(v.arr()[c].num());
    }
  }
  for (float s : cfg.std)
    if (s == 0) throw std::runtime_error(path + ": field \"image_std\" has a zero");
  return cfg;
}

std::string snapshot_identity(const std::string& snapshot_dir) {
  return server::snapshot_export_digest(snapshot_dir);
}

std::string processor_identity(const ProcessorConfig& c) {
  std::string bytes = "qwen2vl-processor-v1";
  identity_u32(bytes, c.min_pixels);
  identity_u32(bytes, c.max_pixels);
  identity_u32(bytes, c.patch);
  identity_u32(bytes, c.temporal_patch);
  identity_u32(bytes, c.merge);
  for (float v : c.mean) identity_float(bytes, v);
  for (float v : c.std) identity_float(bytes, v);
  return server::sha256_hex(bytes.data(), bytes.size());
}

void check_tower_processor_compatibility(uint32_t tower_patch, uint32_t tower_temporal, uint32_t tower_merge,
                                         const ProcessorConfig& c) {
  if (tower_patch == c.patch && tower_temporal == c.temporal_patch && tower_merge == c.merge) return;
  throw std::invalid_argument("vision tower and image processor disagree on patch/temporal patch/merge: tower " +
                              std::to_string(tower_patch) + "/" + std::to_string(tower_temporal) + "/" +
                              std::to_string(tower_merge) + ", processor " + std::to_string(c.patch) + "/" +
                              std::to_string(c.temporal_patch) + "/" + std::to_string(c.merge));
}

std::vector<uint8_t> decode_data_url(std::string_view url) {
  std::string_view payload = url;
  // a URL's scheme is case-insensitive (RFC 3986): HTTP://... is a URL as well
  const auto scheme = [&](std::string_view s) {
    return url.size() >= s.size() &&
           std::equal(s.begin(), s.end(), url.begin(), [](char a, char b) { return a == std::tolower(uint8_t(b)); });
  };
  if (scheme("http://") || scheme("https://"))
    refuse("image URLs are not fetched: send the image as a base64 data URL (\"data:image/png;base64,...\")");
  if (url.starts_with("data:")) {
    if (!url.starts_with("data:image/")) {
      size_t n = std::min<size_t>(url.size(), 24);   // the quote ends before a character, not inside one
      while (n < url.size() && (uint8_t(url[n]) & 0xc0) == 0x80) --n;
      refuse("image data URL must start with \"data:image/\" (got \"" + std::string(url.substr(0, n)) + "\")");
    }
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos) refuse("image data URL has no comma before its base64 payload");
    if (url.substr(0, comma).find(";base64") == std::string_view::npos)
      refuse("image data URL must be base64 (\"data:image/<format>;base64,<payload>\")");
    payload = url.substr(comma + 1);
    // load_image keeps what lies between the first and the second comma.
    payload = payload.substr(0, payload.find(','));
  }
  std::vector<uint8_t> out;
  out.reserve(payload.size() / 4 * 3 + 3);
  uint32_t acc = 0;
  int sextets = 0, pads = 0;
  for (char c : payload) {
    // a pad that completes a group ends the payload: base64.decodebytes (binascii.a2b_base64) reads no further
    if (c == '=' && sextets >= 2 && sextets + ++pads >= 4) break;
    const int v = base64_value(c);
    if (v < 0) continue;  // padding, white space and anything else outside the alphabet
    pads = 0;
    acc = acc << 6 | uint32_t(v);
    if (++sextets == 4) {
      out.push_back(uint8_t(acc >> 16));
      out.push_back(uint8_t(acc >> 8));
      out.push_back(uint8_t(acc));
      sextets = 0;
    }
  }
  if (sextets == 1) refuse("image base64 payload is truncated: it ends inside a character group");
  if (sextets == 2) out.push_back(uint8_t(acc >> 4));
  if (sextets == 3) {
    out.push_back(uint8_t(acc >> 10));
    out.push_back(uint8_t(acc >> 2));
  }
  if (out.empty()) refuse("image base64 payload is empty");
  return out;
}

Picture decode_picture(std::span<const uint8_t> bytes) {
  const Header header = read_header(bytes);
  const Format format = header.format;
  const std::string name = format_names[int(format)];
  const uint64_t pixels = uint64_t(header.width) * header.height;
  int w = 0, h = 0, comp = 0;
  const auto key = transparency_key(format, bytes);

  Image im;
  im.width = header.width;
  im.height = header.height;
  // A picture PIL opens as RGBA is composited onto white, as vLLM's loader does before the processor (Image.new("RGB",
  // size, white).paste(picture, mask=alpha): PIL's blend, 255 x (255 - a) + c x a over 255 rounded as its DIV255);
  // every other one is convert("RGB")'s - its alpha (gray and alpha, a palette's or a colour's tRNS) dropped.
  const auto composite = [&](const uint8_t* rgba) {
    im.rgb.resize(pixels * 3);
    for (uint64_t i = 0; i < pixels; ++i, rgba += 4)
      for (int c = 0; c < 3; ++c) {
        const uint32_t t = 255u * (255u - rgba[3]) + uint32_t(rgba[c]) * rgba[3] + 128u;
        im.rgb[3 * i + c] = uint8_t(((t >> 8) + t) >> 8);
      }
  };
  // libwebp is the decoder PIL uses, with the same defaults.
  if (format == Format::Webp && header.rgba) {
    std::vector<uint8_t> rgba(pixels * 4);
    if (!webp().decode_rgba_into(bytes.data(), bytes.size(), rgba.data(), rgba.size(), 4 * int(im.width)))
      refuse("WebP image cannot be decoded: it is truncated or corrupt");
    composite(rgba.data());
  } else if (format == Format::Webp) {
    im.rgb.resize(pixels * 3);
    if (!webp().decode_rgb_into(bytes.data(), bytes.size(), im.rgb.data(), im.rgb.size(), 3 * int(im.width)))
      refuse("WebP image cannot be decoded: it is truncated or corrupt");
  } else {
    // Every 16-bit PNG keeps its high byte, as stb's 8-bit load does. PIL does the same for colour, but opens 16-bit
    // gray as I;16, whose conversion to RGB clips at 255: a picture of any brightness would reach the model white.
    // A GIF is read with its alpha: stb leaves a transparent pixel black, PIL gives it the palette colour of the
    // transparent index, i.e. the key. The picture is copied out of stb's buffer once that buffer is whole.
    const int channels = format == Format::Gif || header.rgba ? 4 : 3;
    std::unique_ptr<stbi_uc, StbiFree> px(stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &h, &comp, channels));
    if (!px) {
      if (std::strcmp(stbi_failure_reason(), "outofmem") == 0) throw std::bad_alloc();
      refuse(name + " image cannot be decoded: " + stbi_failure_reason());
    }
    if (uint32_t(w) != im.width || uint32_t(h) != im.height) refuse(name + " image changed size while decoding");
    if (header.rgba) {
      composite(px.get());
    } else if (channels == 3) {
      im.rgb.resize(pixels * 3);
      std::memcpy(im.rgb.data(), px.get(), im.rgb.size());
    } else {
      im.rgb.resize(pixels * 3);
      const uint8_t* src = px.get();
      for (uint64_t i = 0; i < pixels; ++i, src += 4)
        std::memcpy(&im.rgb[3 * i], key && src[3] < 128 ? key->data() : src, 3);
    }
  }
  apply_orientation(im, header.orientation);
  return {std::move(im), key};
}

bool webp_available() { return webp().get_features != nullptr; }

common::ThreadBudget& image_threads() {
  static common::ThreadBudget budget(image_helper_threads);
  return budget;
}

ImageInfo probe_image(std::span<const uint8_t> bytes) {
  const Header header = read_header(bytes);
  const bool swap = header.orientation >= 5 && header.orientation <= 8;   // apply_orientation's transposes
  return {format_names[int(header.format)], swap ? header.height : header.width, swap ? header.width : header.height,
          header.peak};
}

Image decode_image(std::span<const uint8_t> bytes) {
  Picture p = decode_picture(bytes);
  if (p.key)
    for (uint64_t i = 0; i < uint64_t(p.image.width) * p.image.height; ++i)
      if (std::memcmp(&p.image.rgb[3 * i], p.key->data(), 3) == 0) std::memset(&p.image.rgb[3 * i], 255, 3);
  return std::move(p.image);
}

std::pair<uint32_t, uint32_t> smart_resize(uint32_t height, uint32_t width, uint32_t factor, uint32_t min_pixels,
                                           uint32_t max_pixels) {
  if (height == 0 || width == 0) refuse("image has no pixels");
  const double ratio = double(std::max(height, width)) / double(std::min(height, width));
  if (ratio > 200) refuse("absolute aspect ratio must be smaller than 200, got " + std::to_string(ratio));
  // Python's round() rounds halves to even, as nearbyint does in the default rounding mode.
  const double f = factor;
  uint64_t h_bar = uint64_t(std::nearbyint(height / f)) * factor;
  uint64_t w_bar = uint64_t(std::nearbyint(width / f)) * factor;
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(double(uint64_t(height) * width) / max_pixels);
    h_bar = std::max<uint64_t>(factor, uint64_t(std::floor(height / beta / f)) * factor);
    w_bar = std::max<uint64_t>(factor, uint64_t(std::floor(width / beta / f)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(double(min_pixels) / double(uint64_t(height) * width));
    h_bar = uint64_t(std::ceil(height * beta / f)) * factor;
    w_bar = uint64_t(std::ceil(width * beta / f)) * factor;
  }
  if (h_bar > UINT32_MAX || w_bar > UINT32_MAX) refuse("resized image is too large");
  return {uint32_t(h_bar), uint32_t(w_bar)};
}

PatchGrid patch_grid(uint32_t height, uint32_t width, const ProcessorConfig& cfg) {
  const auto [h, w] = smart_resize(height, width, cfg.patch * cfg.merge, cfg.min_pixels, cfg.max_pixels);
  return {1, h / cfg.patch, w / cfg.patch};
}

namespace {

// One axis of torch's uint8 antialiased bicubic resize (upsample_bicubic2d_aa on a byte tensor): for each output index the
// first input index, the number of taps, and the taps as fixed-point int16 weights of `precision` bits. This is PIL's
// ImagingResample coefficient computation, with the double arithmetic of torch's HelperInterpBase.
struct Axis {
  std::vector<int32_t> first, count;
  std::vector<int16_t> weight;  // [out][taps]
  int taps = 0;
  unsigned precision = 0;
};

// Keys' cubic with a = -0.5 (cubic_convolution1 / 2 of torch's UpSample.h).
double cubic(double x) {
  constexpr double a = -0.5;
  x = std::abs(x);
  if (x < 1.0) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2.0) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
  return 0.0;
}

Axis axis_weights(int64_t in, int64_t out) {
  Axis ax;
  const double scale = double(in) / double(out);
  const double support = scale >= 1.0 ? 2.0 * scale : 2.0;
  ax.taps = int(std::ceil(support)) * 2 + 1;
  const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
  std::vector<double> wt(size_t(out) * ax.taps);
  ax.first.resize(out);
  ax.count.resize(out);
  double wt_max = 0.0;
  for (int64_t i = 0; i < out; ++i) {
    const double center = scale * (double(i) + 0.5);
    const int64_t xmin = std::max<int64_t>(int64_t(center - support + 0.5), 0);
    int64_t xsize = std::min<int64_t>(int64_t(center + support + 0.5), in) - xmin;
    xsize = std::clamp<int64_t>(xsize, 0, ax.taps);
    double* w = &wt[size_t(i) * ax.taps];
    double total = 0.0;
    for (int64_t j = 0; j < xsize; ++j) {
      w[j] = cubic((double(j + xmin) - center + 0.5) * invscale);
      total += w[j];
    }
    if (total != 0.0)
      for (int64_t j = 0; j < xsize; ++j) {
        w[j] /= total;
        wt_max = std::max(wt_max, w[j]);
      }
    ax.first[i] = int32_t(xmin);
    ax.count[i] = int32_t(xsize);
  }
  // The most fractional bits that keep the largest weight below 2^15.
  for (ax.precision = 0; ax.precision < 22; ++ax.precision)
    if (int(0.5 + wt_max * double(1 << (ax.precision + 1))) >= (1 << 15)) break;
  ax.weight.resize(wt.size());
  for (size_t k = 0; k < wt.size(); ++k) {
    const double v = wt[k] * double(1 << ax.precision);
    ax.weight[k] = int16_t(v < 0 ? int(-0.5 + v) : int(0.5 + v));
  }
  return ax;
}

constexpr uint32_t rows_per_task = 16;
constexpr size_t hash_chunk = size_t(1) << 20;

// The picture resized to out_h x out_w: the horizontal pass first, into a byte buffer, then the vertical one, each
// rounding half up in fixed point and clamping to 0..255, as torch's byte kernels do. An axis whose size is unchanged is
// not resampled.
std::vector<uint8_t> resize_bicubic_u8(const Image& im, uint32_t out_h, uint32_t out_w) {
  const uint32_t in_h = im.height, in_w = im.width;
  if (in_h == out_h && in_w == out_w) return im.rgb;
  const uint8_t* src = im.rgb.data();
  std::vector<uint8_t> mid;
  if (in_w != out_w) {
    const Axis ax = axis_weights(in_w, out_w);
    mid.resize(size_t(in_h) * out_w * 3);
    const int32_t round = 1 << (ax.precision - 1);
    common::parallel_for((in_h + rows_per_task - 1) / rows_per_task, 0, [&](size_t task) {
      for (uint32_t y = uint32_t(task * rows_per_task); y < std::min<uint32_t>(in_h, uint32_t((task + 1) * rows_per_task)); ++y) {
        const uint8_t* row = src + size_t(y) * in_w * 3;
        uint8_t* dst = &mid[size_t(y) * out_w * 3];
        for (uint32_t x = 0; x < out_w; ++x) {
          const int16_t* w = &ax.weight[size_t(x) * ax.taps];
          const uint8_t* p = row + 3 * size_t(ax.first[x]);
          int32_t acc[3] = {round, round, round};
          for (int j = 0; j < ax.count[x]; ++j)
            for (int c = 0; c < 3; ++c) acc[c] += int32_t(p[3 * j + c]) * w[j];
          for (int c = 0; c < 3; ++c) dst[3 * x + c] = uint8_t(std::clamp(acc[c] >> ax.precision, 0, 255));
        }
      }
    }, &image_threads());
    src = mid.data();
  }
  if (in_h == out_h) return mid;
  const Axis ay = axis_weights(in_h, out_h);
  const int32_t round = 1 << (ay.precision - 1);
  const size_t row_bytes = size_t(out_w) * 3;
  std::vector<uint8_t> out(size_t(out_h) * row_bytes);
  common::parallel_for((out_h + rows_per_task - 1) / rows_per_task, 0, [&](size_t task) {
    std::vector<int32_t> acc(row_bytes);
    for (uint32_t y = uint32_t(task * rows_per_task); y < std::min<uint32_t>(out_h, uint32_t((task + 1) * rows_per_task)); ++y) {
      const int16_t* w = &ay.weight[size_t(y) * ay.taps];
      std::fill(acc.begin(), acc.end(), round);
      for (int j = 0; j < ay.count[y]; ++j) {
        const uint8_t* p = src + size_t(ay.first[y] + j) * row_bytes;
        const int32_t wj = w[j];
        for (size_t i = 0; i < row_bytes; ++i) acc[i] += int32_t(p[i]) * wj;
      }
      uint8_t* dst = &out[size_t(y) * row_bytes];
      for (size_t i = 0; i < row_bytes; ++i) dst[i] = uint8_t(std::clamp(acc[i] >> ay.precision, 0, 255));
    }
  }, &image_threads());
  return out;
}

}  // namespace

Patches preprocess(const Image& image, const ProcessorConfig& cfg) {
  const uint32_t p = cfg.patch, m = cfg.merge, t = cfg.temporal_patch;
  const PatchGrid grid = patch_grid(image.height, image.width, cfg);
  const uint32_t rh = grid.h * p, rw = grid.w * p;
  const std::vector<uint8_t> px = resize_bicubic_u8(image, rh, rw);

  // The processor folds the 1/255 rescale into mean and std in float32, then computes (x - mean) / std on the float32
  // pixel: the 256 possible results per channel, rounded to bf16 once.
  const float fold = float(1.0 / (1.0 / 255.0));
  uint16_t lut[3][256];
  for (int c = 0; c < 3; ++c) {
    const float mean = cfg.mean[c] * fold, std = cfg.std[c] * fold;
    for (int v = 0; v < 256; ++v) lut[c][v] = common::f32_to_bf16((float(v) - mean) / std);
  }

  Patches out;
  out.grid_t = grid.t;
  out.grid_h = grid.h;
  out.grid_w = grid.w;
  const size_t dim = size_t(3) * t * p * p;
  out.bf16.resize(size_t(out.grid_h) * out.grid_w * dim);
  // Patch order: merge block row, merge block column, row inside the block, column inside the block.
  const uint32_t blocks_w = out.grid_w / m;
  common::parallel_for(size_t(out.grid_h / m) * blocks_w, 0, [&](size_t block) {
    const uint32_t bh = uint32_t(block / blocks_w), bw = uint32_t(block % blocks_w);
    size_t patch = block * m * m;
    for (uint32_t mh = 0; mh < m; ++mh)
      for (uint32_t mw = 0; mw < m; ++mw, ++patch) {
        uint16_t* dst = &out.bf16[patch * dim];
        const uint8_t* src = &px[3 * (size_t(bh * m + mh) * p * rw + size_t(bw * m + mw) * p)];
        for (int c = 0; c < 3; ++c)
          for (uint32_t row = 0; row < p; ++row) {
            uint16_t* first = dst + (size_t(c) * t * p + row) * p;
            for (uint32_t col = 0; col < p; ++col) first[col] = lut[c][src[3 * (size_t(row) * rw + col) + c]];
            for (uint32_t tt = 1; tt < t; ++tt) std::memcpy(first + size_t(tt) * p * p, first, p * sizeof(uint16_t));
          }
      }
  }, &image_threads());

  out.digest = patches_digest(out.grid_t, out.grid_h, out.grid_w, out.bf16);
  return out;
}

uint64_t preprocess_peak_bytes(uint32_t height, uint32_t width, const ProcessorConfig& cfg) {
  const PatchGrid g = patch_grid(height, width, cfg);
  const uint64_t in = uint64_t(height) * width, out_h = uint64_t(g.h) * cfg.patch, out_w = uint64_t(g.w) * cfg.patch;
  const uint64_t out = out_h * out_w;
  const uint64_t mid = out_w != width ? uint64_t(height) * out_w : 0;   // resize_bicubic_u8's horizontal pass
  const uint64_t patches = 2 * 3 * uint64_t(cfg.temporal_patch) * out;   // bf16 [patches][3 * t * p * p]
  // and the vertical pass's accumulator rows, the axis weights and the digest's chunk hashes: under 1 MiB
  return 3 * in + std::max(3 * (mid + out), 3 * out + patches) + (1 << 20);
}

// The patches are hashed in chunks of a fixed size, so the digest does not depend on how many threads hash them.
std::array<uint8_t, 32> patches_digest(uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, std::span<const uint16_t> bf16) {
  const size_t bytes = bf16.size() * sizeof(uint16_t);
  const size_t chunks = (bytes + hash_chunk - 1) / hash_chunk;
  std::vector<uint8_t> key(12 + 32 * chunks);
  const uint32_t grid[3] = {grid_t, grid_h, grid_w};
  for (int i = 0; i < 3; ++i)
    for (int b = 0; b < 4; ++b) key[4 * i + b] = uint8_t(grid[i] >> (8 * b));
  common::parallel_for(chunks, 0, [&](size_t k) {
    const auto h = server::sha256(reinterpret_cast<const uint8_t*>(bf16.data()) + k * hash_chunk,
                                  std::min(hash_chunk, bytes - k * hash_chunk));
    std::memcpy(&key[12 + 32 * k], h.data(), 32);
  }, &image_threads());
  return server::sha256(key.data(), key.size());
}

}  // namespace vision
