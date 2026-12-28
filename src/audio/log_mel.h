#pragma once
// d1-Omni-2B's log-mel front end (`Lfm3OmniFeatureExtractor` at the checkpoint's processor_config.json: 128 mel bins,
// 16 kHz, n_fft 400, hop 160, Hann window 400, log floor -12, (x + 4) / 4, encoder stride 8) on the host:
//
// - padding: right zeros to whole frames (400 samples at least);
// - the STFT: each Hann-windowed frame's 400-point real DFT (center off, 201 bins) in double, by a mixed-radix FFT
//   (400 = 2^4 x 5^2), with the window torch builds (fp32 cos of n x fp32(2 pi / 400), x -0.5 + 0.5);
// - the power: |X| rounded to fp32, then squared in fp32 (torch's abs then square);
// - the mel: the slaney filters built in double as transformers' mel_filter_bank builds them, cast to fp32, summed
//   against the fp32 powers in double and rounded to fp32;
// - log10 (in double, rounded to fp32), clamped at -12, (x + 4) / 4 in fp32, then one bf16 rounding (the encoder's
//   input cast).
//
// The frames are independent and run over half the hardware threads (common::parallel_for), as the resampler's output
// samples do.
//
// torch's fp32 STFT sums in its own order, so a feature here can differ from the reference by one bf16 ulp where its
// exact value sits within torch's fp32 error of a rounding boundary: the front end is held by a count (at most 1 in
// 1,000 features off, each by one ulp), the filters bitwise.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace audio {

inline constexpr uint32_t kFft = 400, kHop = 160, kBins = kFft / 2 + 1, kMels = 128, kEncoderStride = 8;

size_t padded_length(size_t samples);   // the extractor's pad_length
size_t frames(size_t samples);          // num_frames: 1 + (padded - 400) / 160
size_t tokens(size_t samples);          // num_encoder_tokens(frames): ceil(frames / 8), the encoder's rows

// mel_filter_bank(201, 128, 0, 8000, 16000, norm="slaney", mel_scale="slaney") in fp32, [201][128] as it is laid out
// (frequency bin major)
const std::vector<float>& mel_filters();

// The fp32 log-mel of 16 kHz mono samples, time-major [frames][128] (before the bf16 cast)
std::vector<float> log_mel(std::span<const float> samples);

// The encoder's input: log_mel rounded to bf16 (round to nearest even), [frames][128]
std::vector<uint16_t> features(std::span<const float> samples);

}  // namespace audio
