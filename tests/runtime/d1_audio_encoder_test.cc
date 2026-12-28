// d1_audio_encoder_test - d1-Omni-2B's audio encoder and projector (runtime::lfm3::AudioEncoder) on one card:
//   1. the weights as loaded are AudioEncoder::weights_bytes, byte for byte;
//   2. the chunked downsampler: a clip of 2,100 frames (263 rows, a chunk edge at row 256) in chunks of 256 rows gives
//      the bytes of one chunk over the whole clip, every tap and the projected rows;
//   3. a clip's rows are the same encoded again and after a 600 s clip (7,500 rows: the scratch grown under it);
//   4. against the CPU reference's taps (tools/oracle/d1_ref.py audio at fp32 and bf16: CLIP.fp32.audio.safetensors
//      beside CLIP.bf16.audio.safetensors in the reference folder, every such pair), fed the bf16 reference's own
//      features: the downsampler's output, every layer, the final norm and the projected rows no further from fp32
//      than the bf16 reference. Speech rows: the engine's median row cosine at least the bf16 reference's less 1e-4,
//      and the engine's values past 20 bf16 ulp of fp32 no more than the bf16 reference's plus 1 in 1,000 of those
//      rows' values (the two bf16 paths round apart, so a value one holds the other can miss). Silent rows (every
//      frame the row reads, the downsampler's halo included, at the clip's log-mel floor): the median row cosine
//      alone. A silent row's input is the same vector row after row, so one rounding apart repeats down the run, and
//      the first rows after speech stops amplify it: the one value the engine's downsampled silent rows hold apart
//      in the 10 s clip, fed to the CPU reference, moves its silent count at layer 13 from 57 to 96 and at the
//      projected rows from 526 to 859, and eight correct bf16 orders of the CPU reference span 57..153 and
//      496..1,010 there, while the speech rows stay level at every tap. Each tap's median cosines, largest distance
//      and counts past 20 are printed for both. The ulp is the bf16 ulp at the row's fp32 RMS: a value near zero in
//      a row of magnitude 1 is judged at that row's scale, not at its own exponent.
// SKIP 77 without the snapshot; 4 is skipped (said once) while the reference folder holds no pair.
//
//   d1_audio_encoder_test SNAPSHOT REFERENCE_DIR
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "audio/log_mel.h"
#include "check.h"
#include "common/bf16.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "runtime/lfm3/audio_encoder.h"

namespace {

using runtime::lfm3::AudioEncoder;
constexpr uint32_t H = kernels::lfm3::audio::kHidden, OUT = AudioEncoder::kOutHidden;

// seeded noise at 16 kHz, `frames` log-mel frames long, through the engine's front end
std::vector<uint16_t> noise_features(uint32_t frames, uint64_t seed) {
  std::vector<float> s(400 + size_t(frames - 1) * 160);
  uint64_t r = seed * 0x9E3779B97F4A7C15ull + 1;
  for (float& x : s) {
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    x = float(int32_t(r >> 40) - (1 << 23)) / float(1 << 24);
  }
  std::vector<uint16_t> f = audio::features(s);
  CHECK_EQ(f.size(), size_t(frames) * audio::kMels);
  return f;
}

// One reference file of tools/oracle/d1_ref.py audio.
class Taps {
 public:
  explicit Taps(const std::string& path) : file_(path) {
    uint64_t hlen = 0;
    CHECK(file_.size() >= 8);
    std::memcpy(&hlen, file_.data(), 8);
    CHECK(hlen <= file_.size() - 8);
    start_ = size_t(8 + hlen);
    for (auto& e : loader::SafetensorsSet::parse_header(file_.data(), file_.size())) t_.emplace(e.first, e.second);
  }
  const loader::TensorInfo& info(const std::string& n) const {
    const auto it = t_.find(n);
    if (it == t_.end()) {
      std::fprintf(stderr, "reference taps have no tensor '%s'\n", n.c_str());
      std::exit(1);
    }
    CHECK(it->second.end >= it->second.begin && it->second.end <= file_.size() - start_);
    return it->second;
  }
  // the tensor as fp32 (F32 as it is, BF16 widened), rows x width checked
  std::vector<float> f32(const std::string& n, size_t rows, size_t width) const {
    const loader::TensorInfo& t = info(n);
    CHECK(t.shape.size() == 2 && t.shape[0] == rows && t.shape[1] == width);
    const uint8_t* p = file_.data() + start_ + t.begin;
    std::vector<float> v(rows * width);
    if (t.dtype == "F32") {
      CHECK_EQ(t.end - t.begin, uint64_t(v.size() * 4));
      std::memcpy(v.data(), p, v.size() * 4);
    } else {
      CHECK(t.dtype == "BF16" && t.end - t.begin == uint64_t(v.size() * 2));
      for (size_t i = 0; i < v.size(); ++i) {
        uint16_t b;
        std::memcpy(&b, p + 2 * i, 2);
        v[i] = common::bf16_to_f32(b);
      }
    }
    return v;
  }
  std::vector<uint16_t> bf16(const std::string& n, size_t rows, size_t width) const {
    const loader::TensorInfo& t = info(n);
    CHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == rows && t.shape[1] == width &&
          t.end - t.begin == uint64_t(rows * width * 2));
    std::vector<uint16_t> v(rows * width);
    std::memcpy(v.data(), file_.data() + start_ + t.begin, v.size() * 2);
    return v;
  }
  uint64_t rows(const std::string& n) const { return info(n).shape.at(0); }

 private:
  loader::MappedFile file_;
  size_t start_ = 0;
  std::map<std::string, loader::TensorInfo> t_;
};

struct Distance {
  double max_ulp = 0;
  std::vector<double> cos;    // each row's cosine with fp32
  std::vector<size_t> past;   // each row's values past 20 bf16 ulp (at its row's fp32 RMS) of fp32
};
Distance distance(const std::vector<float>& got, const std::vector<float>& f32, size_t width) {
  Distance d;
  for (size_t r = 0; r < got.size() / width; ++r) {
    double ab = 0, aa = 0, bb = 0;
    size_t past = 0;
    for (size_t c = 0; c < width; ++c) {
      const size_t i = r * width + c;
      ab += double(got[i]) * f32[i];
      aa += double(got[i]) * got[i];
      bb += double(f32[i]) * f32[i];
    }
    int e = 0;
    std::frexp(std::sqrt(bb / double(width)), &e);
    const double ulp = bb == 0 ? 0x1p-133 : std::ldexp(1.0, e - 8);   // one bf16 ulp at the row's RMS
    for (size_t c = 0; c < width; ++c) {
      const size_t i = r * width + c;
      const double u = std::fabs(double(got[i]) - f32[i]) / ulp;
      d.max_ulp = std::max(d.max_ulp, u);
      past += u > 20;
    }
    d.past.push_back(past);
    d.cos.push_back(aa == 0 || bb == 0 ? (aa == bb ? 1.0 : 0.0) : ab / std::sqrt(aa * bb));
  }
  return d;
}

// the median cosine and the count past 20 over the rows whose `silent` is `which` (median 1 over no rows)
std::pair<double, size_t> over(const Distance& d, const std::vector<bool>& silent, bool which) {
  std::vector<double> cos;
  size_t past = 0;
  for (size_t r = 0; r < d.cos.size(); ++r)
    if (silent[r] == which) {
      cos.push_back(d.cos[r]);
      past += d.past[r];
    }
  if (cos.empty()) return {1.0, 0};
  std::nth_element(cos.begin(), cos.begin() + long(cos.size() / 2), cos.end());
  return {cos[cos.size() / 2], past};
}

l0::Context* card = nullptr;
std::vector<uint16_t> host(const AudioEncoder::Encoded& e) {   // the clip's rows off the card
  CHECK_EQ(e.rows->size(), size_t(e.n) * OUT * 2);
  std::vector<uint16_t> v(size_t(e.n) * OUT);
  l0::CmdList::immediate(*card).copy(v.data(), e.rows->ptr(), e.rows->size());
  return v;
}

std::vector<float> widen(const std::vector<uint16_t>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = common::bf16_to_f32(v[i]);
  return o;
}

void against_reference(AudioEncoder& enc, const std::string& f32_path, const std::string& bf16_path) {
  const Taps r32(f32_path), r16(bf16_path);
  const uint64_t T = r16.rows("features"), n = r16.rows("rows");
  std::vector<std::vector<uint16_t>> taps;
  const std::vector<uint16_t> features = r16.bf16("features", T, audio::kMels);
  const AudioEncoder::Encoded e = enc.encode(features, AudioEncoder::kChunkRows, &taps);
  const std::vector<uint16_t> rows = host(e);
  CHECK_EQ(rows.size(), size_t(n) * OUT);
  CHECK_EQ(taps.size(), size_t(AudioEncoder::kLayers + 2));
  // silent rows: row r's downsampler reads frames 8r - 7 .. 8r + 7 (three stride-2 3x3 convolutions), each at the floor
  auto lower = [](uint16_t a, uint16_t b) { return common::bf16_to_f32(a) < common::bf16_to_f32(b); };
  const uint16_t floor = *std::min_element(features.begin(), features.end(), lower);
  std::vector<bool> silent(n);
  for (uint64_t r = 0; r < n; ++r) {
    const uint64_t a = 8 * r >= 7 ? 8 * r - 7 : 0, b = std::min(T, 8 * r + 8);
    silent[r] = std::all_of(features.begin() + long(a * audio::kMels), features.begin() + long(b * audio::kMels),
                            [&](uint16_t v) { return v == floor; });
  }
  const size_t quiet = size_t(std::count(silent.begin(), silent.end(), true));
  std::printf("   %s: %llu frames, %llu rows (%zu silent), %.2f ms\n",
              std::filesystem::path(f32_path).filename().c_str(), (unsigned long long)T, (unsigned long long)n, quiet,
              e.ms);
  std::printf("   | tap | engine median cos (speech / silent) | bf16 median cos | engine max ulp | bf16 max ulp | "
              "engine past 20 (speech / silent) | bf16 past 20 |\n   |---|---|---|---|---|---|---|\n");
  for (size_t i = 0; i <= taps.size(); ++i) {
    const std::string name = i == 0                  ? "downsample"
                             : i < taps.size() - 1   ? "layer." + std::to_string(i - 1)
                             : i == taps.size() - 1  ? "norm"
                                                     : "rows";
    const size_t width = i == taps.size() ? OUT : H;
    const std::vector<float> want = r32.f32(name, n, width), ref16 = r16.f32(name, n, width),
                             got = widen(i == taps.size() ? rows : taps[i]);
    const Distance de = distance(got, want, width), db = distance(ref16, want, width);
    const auto [cos_e, past_e] = over(de, silent, false);
    const auto [cos_b, past_b] = over(db, silent, false);
    const auto [qcos_e, qpast_e] = over(de, silent, true);
    const auto [qcos_b, qpast_b] = over(db, silent, true);
    std::printf("   | %s | %.6f / %.6f | %.6f / %.6f | %.1f | %.1f | %zu / %zu | %zu / %zu of %zu |\n", name.c_str(),
                cos_e, qcos_e, cos_b, qcos_b, de.max_ulp, db.max_ulp, past_e, qpast_e, past_b, qpast_b, got.size());
    CHECK(cos_e >= cos_b - 1e-4);
    CHECK(qcos_e >= qcos_b - 1e-4);
    CHECK(past_e * 1000 <= past_b * 1000 + (n - quiet) * width);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: d1_audio_encoder_test SNAPSHOT REFERENCE_DIR\n");
    return 2;
  }
  std::string snapshot;
  try {
    snapshot = loader::resolve_snapshot(argv[1]);
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  if (!runtime::lfm3::has_audio(snapshot)) {
    std::printf("SKIP: %s has no audio encoder\n", argv[1]);
    return 77;
  }
  l0::Context ctx(0);
  card = &ctx;
  AudioEncoder enc(ctx, snapshot);
  std::printf("d1_audio_encoder_test on %s\n", ctx.name().c_str());
  CHECK_EQ(enc.weight_bytes(), AudioEncoder::weights_bytes());
  std::printf("1. weights %.1f MB as loaded, AudioEncoder::weights_bytes\n", enc.weight_bytes() / 1e6);

  const std::vector<uint16_t> clip = noise_features(2100, 1);
  std::vector<std::vector<uint16_t>> chunked_taps, whole_taps;
  const AudioEncoder::Encoded chunked = enc.encode(clip, AudioEncoder::kChunkRows, &chunked_taps);
  CHECK_EQ(host(chunked).size(), size_t(263) * OUT);
  const AudioEncoder::Encoded whole = enc.encode(clip, 263, &whole_taps);
  CHECK(chunked_taps == whole_taps);
  CHECK(host(chunked) == host(whole));
  std::printf("2. 2100 frames (263 rows) in chunks of 256 rows: every tap and the projected rows bitwise one chunk\n");

  CHECK(host(enc.encode(clip)) == host(chunked));
  const std::vector<uint16_t> long_clip = noise_features(59999, 2);
  const AudioEncoder::Encoded big = enc.encode(long_clip);
  CHECK_EQ(host(big).size(), size_t(7500) * OUT);
  CHECK(host(enc.encode(clip)) == host(chunked));
  std::printf("3. the clip's rows the same again and after a 600 s clip (7500 rows, %.2f ms)\n", big.ms);

  namespace fs = std::filesystem;
  size_t pairs = 0;
  if (fs::is_directory(argv[2]))
    for (const fs::directory_entry& f : fs::directory_iterator(argv[2])) {
      const std::string p = f.path().string(), tail = ".fp32.audio.safetensors";
      if (p.size() <= tail.size() || p.compare(p.size() - tail.size(), tail.size(), tail) != 0) continue;
      const std::string b = p.substr(0, p.size() - tail.size()) + ".bf16.audio.safetensors";
      if (!fs::exists(b)) continue;
      against_reference(enc, p, b);
      ++pairs;
    }
  if (pairs == 0)
    std::printf("4. skipped: %s holds no CLIP.fp32.audio.safetensors with its .bf16 beside it\n", argv[2]);
  else
    std::printf("4. %zu clips against the CPU reference's taps: every tap within the bf16 reference's distance\n",
                pairs);
  std::printf("d1_audio_encoder_test OK\n");
  return 0;
}
