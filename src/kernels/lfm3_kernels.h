#pragma once
#include <array>
#include <string>
#include <string_view>

#include "kernels/lfm3_variants.h"

// LFM3's prompt-pass binaries (d1-Omni-2B's text model), looked up by role in the generated table (the lfm3 rows of
// src/kernels/CMakeLists.txt). The shapes are d1-Omni-2B's: hidden 2048, 16 / 4 heads x 128, q||k||v||gate 3088
// (pitch 3328), window 256; a pass holds at most kRows rows (the kol_prep.cl builds' M: their Σ² stride).
namespace kernels::lfm3 {

inline constexpr unsigned kRows = 65536, kHidden = 2048, kQHeads = 16, kKvHeads = 4, kHd = 128;
inline constexpr unsigned kQkvN = 3088, kQkvLd = 3328, kWindow = 256, kTaps = 7;
inline constexpr unsigned kG = 16;                                    // pf_res_fold / norm / post-add chunks
inline constexpr unsigned kNormW = 16;                                // kol_norm_finish's work-groups a row
inline constexpr unsigned kConvWg = 256;
inline constexpr unsigned kKt = 64, kRpw = 8, kHpw = 4;               // the flash's key tile, rows, heads a work-group
inline constexpr unsigned kSetRpw = 16;                               // the full layers' `set` flash: rows a sub-group

inline std::string name(std::string_view role, std::array<unsigned, 4> key = {}) {
  return std::string(variant(kVariants, role, key));
}
inline std::string embed_variant() { return name("embed"); }
inline std::string fold_variant(bool zero) { return name("fold", {zero}); }
inline std::string norm_variant() { return name("norm"); }
inline std::string post_add_variant() { return name("post_add"); }
// b16: over the W8A8 GEMM's bf16 store of the linear before (PART_BF16), else its fp32 sums. `segs` (here and below):
// the SEGS build of a pass that holds several sequences, each kernel stopping at a row's sequence (its last argument,
// the row table u32 [rows][4]: first row, end, end of the state rows, spare)
inline std::string attn_prep_variant(bool b16, bool segs = false) { return name("attn_prep", {b16, segs}); }
inline std::string flash_variant(bool sliding, bool segs = false) { return name("flash", {sliding, segs}); }
// the full layers' `set` mask with the query in the lane (kol_pf_attn.cl QLANE): P hi + lo, or one bf16 (pv_one)
inline std::string flash_set_variant(bool pv_one, bool segs = false) { return name("flash_set", {pv_one, segs}); }
// the sliding layers' window on the query-in-the-lane walk (QLANE, P hi + lo)
inline std::string flash_window_variant(bool segs = false) { return name("flash_window", {segs}); }
inline std::string conv_variant(bool b16, bool segs = false) { return name("conv", {b16, segs}); }
// W8A8: the convolution ending in out_proj's rotation and quantisation, at had_sg sub-groups a 1024-block
inline std::string conv_quant_variant(unsigned had_sg, bool segs = false) {
  return name("conv_quant", {had_sg, segs});
}
inline std::string quant_variant(unsigned K) { return name("quant", {K}); }
// the fused norms (pf_norm_fused.cl) at had_sg (1 or 4) sub-groups a 1024-block
inline std::string norm_quant_variant(bool sandwich, unsigned had_sg) { return name("norm_quant", {sandwich, had_sg}); }
inline std::string sandwich_variant(unsigned had_sg, bool b16) { return name("sandwich", {had_sg, b16}); }

// d1-Omni-2B's audio encoder (an LFM2 over one clip's rows) and its downsampler: hidden 768, 8 / 4 heads x 96,
// q||k||v 1536, a causal window of 32, 3 conv taps; the downsampler's maps hold 256 channels over 128 mel bins. A clip
// is at most kRows rows (the attention prep build's M).
namespace audio {
inline constexpr unsigned kRows = 7680, kHidden = 768, kQHeads = 8, kKvHeads = 4, kHd = 96;
inline constexpr unsigned kQkvN = 1536, kWindow = 32, kTaps = 3;
inline constexpr unsigned kMel = 128, kConvCh = 256;                  // lfm3_audio_conv's work-group is kConvCh
inline constexpr unsigned kRpw = 16, kHpw = 2;                        // the flash: rows a sub-group, heads a work-group
inline constexpr unsigned kG = 3;                                     // pf_res_fold / norm chunks (and the norm's WGs)
// the 3x3 stride-2 convolutions: conv_in (one input channel, SiLU) or the depthwise ones
inline std::string conv_variant(bool depthwise) { return name("audio_conv", {depthwise}); }
inline std::string short_conv_variant() { return name("audio_short_conv"); }
inline std::string attn_prep_variant() { return name("audio_attn_prep"); }
inline std::string flash_variant() { return name("audio_flash"); }
// pf_res_fold at 768: `fold` a linear's fp32 sums into the residual first, or the residual as it is
inline std::string fold_variant(bool fold) { return name("audio_fold", {fold}); }
inline std::string norm_variant() { return name("audio_norm"); }
inline std::string ln_variant() { return name("audio_ln"); }   // the projector's LayerNorm (vis_ln)
}  // namespace audio

}  // namespace kernels::lfm3
