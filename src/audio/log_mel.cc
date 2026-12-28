#include "audio/log_mel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <numbers>

#include "common/parallel_for.h"

namespace audio {
namespace {

using cplx = std::complex<double>;

// a x b of finite values: std::complex's operator* without its call for NaN operands, the same bits
cplx mul(cplx a, cplx b) {
  return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

constexpr std::array<uint32_t, 4> kFactors = {4, 4, 5, 5};   // 400

// W_400^m = exp(-2 pi i m / 400)
const std::array<cplx, kFft>& twiddles() {
  static const std::array<cplx, kFft> w = [] {
    std::array<cplx, kFft> t;
    for (uint32_t m = 0; m < kFft; ++m) {
      const double a = 2.0 * std::numbers::pi * double(m) / double(kFft);
      t[m] = cplx(std::cos(a), -std::sin(a));
    }
    return t;
  }();
  return w;
}

// out[k] = sum over n < len of in[n x stride] W_len^(n k), decimation in time over kFactors[level..]
void fft(const cplx* in, size_t stride, cplx* out, size_t len, size_t level) {
  if (len == 1) {
    out[0] = in[0];
    return;
  }
  const auto& w = twiddles();
  const size_t p = kFactors[level], m = len / p, step = kFft / len;
  for (size_t q = 0; q < p; ++q) fft(in + q * stride, stride * p, out + q * m, m, level + 1);
  std::array<cplx, 5> y;
  for (size_t k = 0; k < m; ++k) {
    for (size_t q = 0; q < p; ++q) y[q] = mul(out[q * m + k], w[(q * k * step) % kFft]);
    for (size_t s = 0; s < p; ++s) {
      cplx sum = y[0];
      for (size_t q = 1; q < p; ++q) sum += mul(y[q], w[(q * s * m * step) % kFft]);
      out[k + s * m] = sum;
    }
  }
}

// torch.hann_window(400) (periodic): cos of n x fp32(2 pi / 400) in fp32, x -0.5, + 0.5
const std::array<float, kFft>& window() {
  static const std::array<float, kFft> w = [] {
    std::array<float, kFft> t;
    const float c = float(std::numbers::pi * 2.0 / double(kFft));
    for (uint32_t n = 0; n < kFft; ++n) t[n] = std::cos(float(n) * c) * -0.5f + 0.5f;
    return t;
  }();
  return w;
}

// transformers.audio_utils: hertz_to_mel / mel_to_hertz with mel_scale="slaney"
double hertz_to_mel(double freq) {
  const double logstep = 27.0 / std::log(6.4);
  double mels = 3.0 * freq / 200.0;
  if (freq >= 1000.0) mels = 15.0 + std::log(freq / 1000.0) * logstep;
  return mels;
}

double mel_to_hertz(double mels) {
  const double logstep = std::log(6.4) / 27.0;
  double freq = 200.0 * mels / 3.0;
  if (mels >= 15.0) freq = 1000.0 * std::exp(logstep * (mels - 15.0));
  return freq;
}

struct Bank {
  std::vector<float> filters;               // [201][128]
  std::array<uint32_t, kMels> lo{}, hi{};   // each mel's nonzero bins [lo, hi)
};

const Bank& bank() {
  static const Bank b = [] {
    Bank out;
    constexpr uint32_t points = kMels + 2;
    const double mel_max = hertz_to_mel(8000.0), mel_min = hertz_to_mel(0.0);
    const double step = (mel_max - mel_min) / double(points - 1);   // np.linspace(mel_min, mel_max, 130)
    std::array<double, points> freqs;
    for (uint32_t i = 0; i < points; ++i) freqs[i] = mel_to_hertz(double(i) * step + mel_min);
    freqs[points - 1] = mel_to_hertz(mel_max);
    std::array<double, points - 1> diff;
    for (uint32_t j = 0; j + 1 < points; ++j) diff[j] = freqs[j + 1] - freqs[j];
    out.filters.resize(size_t(kBins) * kMels);
    for (uint32_t i = 0; i < kBins; ++i) {
      const double fft = double(i) * (8000.0 / double(kBins - 1));   // np.linspace(0, 8000, 201)
      for (uint32_t j = 0; j < kMels; ++j) {
        const double down = -(freqs[j] - fft) / diff[j], up = (freqs[j + 2] - fft) / diff[j + 1];
        const double v = std::max(0.0, std::min(down, up)) * (2.0 / (freqs[j + 2] - freqs[j]));
        out.filters[size_t(i) * kMels + j] = float(v);
      }
    }
    for (uint32_t j = 0; j < kMels; ++j) {
      uint32_t lo = kBins, hi = 0;
      for (uint32_t i = 0; i < kBins; ++i)
        if (out.filters[size_t(i) * kMels + j] != 0.0f) lo = std::min(lo, i), hi = i + 1;
      out.lo[j] = std::min(lo, hi);
      out.hi[j] = hi;
    }
    return out;
  }();
  return b;
}

uint16_t bf16(float v) {   // round to nearest even (the features are finite)
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

size_t padded_length(size_t samples) {
  if (samples < kFft) return kFft;
  const size_t r = (samples - kFft) % kHop;
  return samples + (r ? kHop - r : 0);
}

size_t frames(size_t samples) { return 1 + (padded_length(samples) - kFft) / kHop; }

size_t tokens(size_t samples) { return (frames(samples) + kEncoderStride - 1) / kEncoderStride; }

const std::vector<float>& mel_filters() { return bank().filters; }

std::vector<float> log_mel(std::span<const float> samples) {
  const size_t t = frames(samples.size());
  const Bank& b = bank();
  const auto& win = window();
  std::vector<float> out(t * kMels);
  const auto frame = [&](size_t f) {
    std::array<cplx, kFft> in, spectrum;
    std::array<float, kBins> power;
    const size_t at = f * kHop;
    for (uint32_t n = 0; n < kFft; ++n)
      in[n] = cplx(at + n < samples.size() ? double(samples[at + n]) * double(win[n]) : 0.0, 0.0);
    fft(in.data(), 1, spectrum.data(), kFft, 0);
    for (uint32_t k = 0; k < kBins; ++k) {
      const float mag = float(std::hypot(spectrum[k].real(), spectrum[k].imag()));
      power[k] = mag * mag;
    }
    float* row = &out[f * kMels];
    for (uint32_t j = 0; j < kMels; ++j) {
      double sum = 0.0;
      for (uint32_t i = b.lo[j]; i < b.hi[j]; ++i) sum += double(b.filters[size_t(i) * kMels + j]) * double(power[i]);
      const float lg = std::max(float(std::log10(double(float(sum)))), -12.0f);
      row[j] = (lg + 4.0f) / 4.0f;
    }
  };
  constexpr size_t kFramesPerTask = 64;   // the frames share nothing
  common::parallel_for((t + kFramesPerTask - 1) / kFramesPerTask, 0, [&](size_t task) {
    for (size_t f = task * kFramesPerTask; f < std::min(t, (task + 1) * kFramesPerTask); ++f) frame(f);
  });
  return out;
}

std::vector<uint16_t> features(std::span<const float> samples) {
  const std::vector<float> mel = log_mel(samples);
  std::vector<uint16_t> out(mel.size());
  for (size_t i = 0; i < mel.size(); ++i) out[i] = bf16(mel[i]);
  return out;
}

}  // namespace audio
