#include "audio/resample.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <string>

#include "common/parallel_for.h"

namespace audio {

std::vector<float> mono(const Clip& clip) {
  const uint32_t c = clip.channels;
  if (c == 1) return clip.samples;
  std::vector<float> out(clip.frames());
  for (size_t f = 0; f < out.size(); ++f) {
    float sum = 0.0f;
    for (uint32_t k = 0; k < c; ++k) sum += clip.samples[f * c + k];
    out[f] = sum / float(c);
  }
  return out;
}

size_t resampled_length(size_t n, uint32_t rate, uint32_t target) {
  const uint32_t g = std::gcd(rate, target);
  const uint64_t old = rate / g, nw = target / g;
  return size_t((nw * n + old - 1) / old);
}

std::vector<float> resample(std::span<const float> samples, uint32_t rate, uint32_t target) {
  if (rate == target) return {samples.begin(), samples.end()};
  const uint32_t g = std::gcd(rate, target);
  const uint32_t old = rate / g, nw = target / g;
  if (old > kMaxResampleStep)
    throw Refused("a sampling rate of " + std::to_string(rate) + " Hz: its ratio to " + std::to_string(target) +
                  " Hz reduces to " + std::to_string(nw) + " / " + std::to_string(old) + ", past the " +
                  std::to_string(kMaxResampleStep) + "-sample step this server resamples");
  constexpr int zeros = 6;
  constexpr double rolloff = 0.99;
  const double cut = double(std::min(old, nw)) * rolloff;              // Python floats
  const int64_t width = int64_t(std::ceil(zeros * double(old) / cut));
  const size_t taps = size_t(2 * width + old);
  // the filter as d1's torch code builds it, every step in fp32 (a Python float scalar meets a float32 tensor as fp32)
  const float cutf = float(cut), pif = float(std::numbers::pi), scale = float(cut / double(old));
  std::vector<float> kernel(size_t(nw) * taps);
  for (uint32_t p = 0; p < nw; ++p) {
    const float t0 = -float(p) / float(nw);   // arange(0, -new, -1) / new
    for (size_t k = 0; k < taps; ++k) {
      float t = (t0 + float(int64_t(k) - width) / float(old)) * cutf;
      t = std::min(std::max(t, -float(zeros)), float(zeros));
      float window = std::cos(t * pif / float(zeros) / 2.0f);
      window = window * window;
      t = t * pif;
      kernel[p * taps + k] = (t == 0.0f ? 1.0f : std::sin(t) / t) * (window * scale);
    }
  }
  // conv1d over the input padded with `width` zeros before and `width + old` after, stride `old`: output frame f, phase
  // p (output sample f x new + p) is the sum over k of padded[f x old + k] x kernel[p][k]
  const size_t n = samples.size(), out_len = resampled_length(n, rate, target);
  std::vector<float> out(out_len);
  const auto sample = [&](size_t j) {
    const size_t f = j / nw, p = j % nw;
    const int64_t start = int64_t(f) * old - width;   // the input sample under tap 0
    const float* h = &kernel[p * taps];
    const size_t k0 = size_t(std::max<int64_t>(0, -start));
    const size_t k1 = size_t(std::min<int64_t>(int64_t(taps), int64_t(n) - start));
    double acc[4] = {0, 0, 0, 0};
    size_t k = k0;
    for (; k + 4 <= k1; k += 4)
      for (size_t u = 0; u < 4; ++u) acc[u] += double(samples[size_t(start + int64_t(k + u))]) * double(h[k + u]);
    for (; k < k1; ++k) acc[0] += double(samples[size_t(start + int64_t(k))]) * double(h[k]);
    out[j] = float((acc[0] + acc[1]) + (acc[2] + acc[3]));
  };
  constexpr size_t kSamplesPerTask = 8192;   // the output samples share nothing
  common::parallel_for((out_len + kSamplesPerTask - 1) / kSamplesPerTask, 0, [&](size_t task) {
    for (size_t j = task * kSamplesPerTask; j < std::min(out_len, (task + 1) * kSamplesPerTask); ++j) sample(j);
  });
  return out;
}

std::vector<float> to_16k(const Clip& clip) { return resample(mono(clip), clip.rate); }

}  // namespace audio
