#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "kernels/lfm3_kernels.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

// d1-Omni-2B's audio encoder and projector on one card, bf16 (model.audio_encoder.*, model.audio_projector.*): one
// clip's log-mel features in, its projected rows out - the rows the prompt pass writes over the clip's <|audio|> run.
//
// - The downsampler: conv_in (3x3 stride 2, one input channel -> 256, bias, SiLU), conv_mid (depthwise 3x3 stride 2,
//   bias), lin_mid (1x1: a GEMM over the channels, bias, SiLU), conv_end and lin_end the same, lin_out (the 16 mel
//   bins x 256 channels of a row -> 768, bias). The maps are time-major [t][f][c]; lin_out's 4096 weight columns are
//   permuted at load from the checkpoint's c x 16 + f to f x 256 + c. It runs in chunks of kChunkRows output rows
//   (2,048 frames), each chunk's input taking the 7 frames of halo its first row reads (the convolution kernel reads
//   the clip's rows by their clip index and pads only at the clip's ends), so a chunk's bytes are the whole clip's run
//   and conv_in's map stays 34 MB however long the clip.
// - The LFM2 over all of a clip's rows at once: 17 layers (10 short convolutions of 3 taps, 7 attention layers with a
//   causal window of 32 keys, 8 / 4 heads of 96, RoPE theta 1e6 over the whole head), each x = x + mixer(norm(x)),
//   x = x + mlp(norm(x)) (RMSNorm eps 1e-5, plain w), then the final norm.
// - The projector: LayerNorm (eps 1e-5, with bias), linear_1 + bias + GELU (erf), linear_2 + bias.
//
// A clip is encoded alone, its positions from 0: its rows never depend on another clip, on the sequence that reads
// them or on the request around it.
namespace runtime::lfm3 {

// config.json names an audio encoder (audio_encoder_config) and the checkpoint holds its tensors: d1-Omni-2B yes,
// d1-2B no.
bool has_audio(const std::string& snapshot);

class AudioEncoder {
 public:
  static constexpr uint32_t kChunkRows = 256;   // the downsampler's chunk, in output rows
  static constexpr uint32_t kMaxRows = kernels::lfm3::audio::kRows;   // a clip's most rows (600 s is 7,500)
  static constexpr uint32_t kOutHidden = 2048;      // the projected rows' width (the text model's hidden)
  static constexpr uint32_t kLayers = 17, kAttnLayers = 7, kInter = 1792;

  // Throws naming a config field the kernels are not built for, or a missing or mis-shaped tensor.
  AudioEncoder(l0::Context& ctx, const std::string& snapshot);
  ~AudioEncoder();
  AudioEncoder(const AudioEncoder&) = delete;
  AudioEncoder& operator=(const AudioEncoder&) = delete;

  struct Encoded {
    // bf16 [n][kOutHidden], n = ceil(frames / 8), on the card, where the pass reads them: no read back to the host
    // (31 MB for a 600 s clip)
    std::shared_ptr<const l0::Mem> rows;
    uint32_t n = 0;
    double ms = 0;   // the encode's wall time, the features' upload included
    // B70_PREFILL_PROFILE=2: (stage, entry) -> launches, device ms (ds_conv, ds_lin, fold, conv_in, conv, qkv,
    // attn_prep, flash, conv_out, o_proj, w13, w2, proj)
    std::map<std::pair<std::string, std::string>, std::pair<size_t, double>> profile;
  };
  // One clip: `features` bf16 [frames][128] (audio::features). `chunk_rows`: the downsampler's chunk (the test runs one
  // chunk over a whole clip to hold the chunks to it). `taps`, when given, gets the residual after the downsampler,
  // after each layer and the final norm's output, each bf16 [n][768] (the reference's taps; a host wait each).
  Encoded encode(std::span<const uint16_t> features, uint32_t chunk_rows = kChunkRows,
                 std::vector<std::vector<uint16_t>>* taps = nullptr);

  size_t weight_bytes() const { return weight_bytes_; }
  // The device bytes of the weights as loaded, and of the scratch for clips of up to `rows` rows with chunks of
  // `chunk_rows` (every allocation encode makes, byte for byte).
  static size_t weights_bytes();
  static size_t scratch_bytes(uint32_t rows, uint32_t chunk_rows = kChunkRows);

 private:
  struct Lin;
  struct Layer;
  void linear(const Lin& w, const void* x, uint32_t C, void* out);
  void reserve(uint32_t rows, uint32_t chunk_rows);
  l0::Mem& up(const void* p, size_t bytes);

  l0::Context& ctx_;
  prefill::Context cx_;
  prefill::KernelCache kc_;
  std::vector<std::unique_ptr<l0::Mem>> weights_;
  size_t weight_bytes_ = 0;
  std::vector<Layer> layers_;
  std::unique_ptr<Lin> lin_mid_, lin_end_, lin_out_, proj1_, proj2_;
  const l0::Mem *conv_taps_[3] = {}, *conv_bias_[3] = {}, *lin_bias_[3] = {}, *final_norm_ = nullptr,
                *ln_w_ = nullptr, *ln_b_ = nullptr, *proj_bias_[2] = {}, *rope_ = nullptr;
  std::unique_ptr<l0::Mem> ctrl_;
  // the downsampler's chunk buffers (sized for chunk_cap_ rows) and a clip's rows (cap_, pad 256)
  uint32_t chunk_cap_ = 0, cap_ = 0;
  std::unique_ptr<l0::Mem> map1_, map2_, map3_, sums_;
  std::unique_ptr<l0::Mem> feat_, resid_, x_, y_, part_, h_, aq_, k_, v_, p1_, sumsq_;
};

}  // namespace runtime::lfm3
