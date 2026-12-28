// Muse Glimmer 1.5's vision tower kernels on the card, each against the model's definition on the host; no
// checkpoint, synthetic inputs, one card.
//
// The definition is transformers 5.27.1, models/muse_glimmer/modeling_muse_glimmer.py and vision_utils.py, run in
// bf16 as the checkpoint is stored (a Linear's output and every stored activation is a bf16, the arithmetic between
// two stores is fp32), and the release's packed_quant_config.json rule for the tower's quantised linears. Each
// section names what it follows:
//
//   muse_vis_dequant_q4      int4_affine, groups of 32 along K: bf16(q * scale + min), column 2j in the low nibble
//   muse_vis_dequant_i8      int8_symmetric, groups of 32: bf16(w * scale)
//   muse_vis_pos_embed       MuseGlimmerVisionPatchEmbedder.forward: the patch Linear's bf16 output plus the position
//                            table read through get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]],
//                            bilinear, align_corners False, padding "zeros"): four taps times their fp32 weights,
//                            summed in tap order, rounded to bf16, added in bf16
//   muse_vis_gather          hidden_states[window_index] and hidden_states[argsort(window_index)], the index from
//                            get_vision_window_index (windows of 32 x 32 patches)
//   muse_vis_qkv_rope        MuseGlimmerVisionAttention: q, k, v = Linear + bias in bf16; apply_rotary_pos_emb_vision
//                            in fp32 (q cos + rotate_half(q) sin), rounded once; the angles from
//                            MuseGlimmerVisionRotaryEmbedding over position ids (w + 1, h + 1) in window order, their
//                            cos and sin in fp32 as an fp32 run of the tower holds them (a bf16 run of transformers
//                            rounds cos and sin to bf16 before the rotation; the kernel does not)
//   muse_vis_pixel_shuffle   MuseGlimmerVisionModel.pixel_shuffle with get_vision_pixel_shuffle_index
//   muse_vis_rms_norm        MuseGlimmerRMSNorm(with_scale False) on the projection's bf16 output: x * pow(mean(x^2) +
//                            eps, -0.5) in fp32 (torch's pow at -0.5 is 1 / sqrt), rounded once
//
// and the shared kernels the tower and the text engine launch in builds no other kernel test loads:
//
//   vis_ln_1536              nn.LayerNorm(1536, eps 1e-5): ((x - mean) * rstd) * w + b in fp32, rounded once
//   vis_epi_resid            the residual add after a Linear with a bias: bf16(y + bf16(C + bias))
//   vis_epi_gelu_erf         nn.GELU() of a Linear's bf16 output: 0.5 h (1 + erf(h / sqrt 2)) in fp32, rounded once
//   vis_flash_attn_hd96      the attention of one window or of the whole image: softmax(q k^T / sqrt 96) v
//   muse_argmax_stage1_M1, muse_argmax_stage2, muse_argmax_stage2_W16   torch.argmax over 202,048 logits, 1 to 16 rows
//   pf_gemm_T0_B16_RG8       the prompt pass's bf16 GEMM: bf16(sum_k A[m][k] B[k][n])
//
// Bytes are compared wherever the definition fixes them. Two things it does not fix are taken out of the result
// (tests/kernels/muse_kref.h): a sum's order, by rows whose partial sums are exact in fp32, and the last units of cos,
// sin and erf, by an interval: the value is computed in double, the error the card's function may have (OpenCL:
// cos and sin 4 ulp, erf 16 ulp) is added on both sides, and the card's bf16 must lie between the roundings of the two
// ends. Where both ends round alike, which is nearly everywhere, that is one word. Each host operation is one fp32
// operation written through double (the product or sum of two fp32 values is exact in double, so the one rounding
// back is IEEE's), which keeps a host compiler's fused multiply-add out of the reference.
//
// Two things here are the kernels' own contract, not the model's: the argmax of a row holding NaN (a NaN never wins;
// torch.argmax would return it) and the layout the kernels read and write (stated in vis_muse.cl).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/muse_kref.h"

namespace {
using namespace muse_kref;

constexpr uint32_t kVisH = 1536, kHeads = 16, kVisHd = 96, kHalf = 48, kSide = 32, kMerge = 2;
constexpr uint32_t kTextH = 6656;
constexpr uint8_t kFill = 0xA5;
constexpr uint16_t kFill16 = 0xA5A5;

// one fp32 operation, rounded once
float mul(float a, float b) { return float(double(a) * double(b)); }
float add(float a, float b) { return float(double(a) + double(b)); }
float sub(float a, float b) { return float(double(a) - double(b)); }
float quo(float a, float b) { return float(double(a) / double(b)); }

uint32_t mix(uint32_t a, uint32_t b, uint32_t c = 0) {
  uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  return h;
}
// a finite, non-zero bf16 word that depends on every index: a move to the wrong place shows
uint16_t word(uint32_t a, uint32_t b, uint32_t c = 0) {
  const uint32_t h = mix(a, b, c);
  return uint16_t((h & 0x8000u) | 0x3800u | (h & 0x07FFu));
}
std::vector<uint16_t> normal_bf16(std::mt19937& rng, size_t n, float sd) {
  std::normal_distribution<float> nd(0.0f, sd);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = f32_to_bf16(nd(rng));
  return v;
}
std::vector<float> normal_f32(std::mt19937& rng, size_t n, float sd) {
  std::normal_distribution<float> nd(0.0f, sd);
  std::vector<float> v(n);
  for (auto& x : v) x = nd(rng);
  return v;
}

// muse_kref::bf16_of with everything below 2^-120 taken as a signed zero (an end of an interval around 0).
uint16_t round16(double v) {
  if (std::fabs(v) < 0x1p-120) return std::signbit(v) ? 0x8000 : 0;
  return bf16_of(v);
}
// The card's bf16 `got` lies between the roundings of exact - err and exact + err. Returns whether the two ends
// round to one word (the value is then fixed).
struct Interval {
  size_t n = 0, open = 0, out = 0;
  void check(uint16_t got, double exact, double err, const std::string& what, size_t at) {
    const uint16_t lo = round16(exact - err), hi = round16(exact + err);
    const float fl = bf16_to_f32(lo), fh = bf16_to_f32(hi), fg = bf16_to_f32(got);
    ++n;
    open += fl != fh;
    if (!(fg >= fl && fg <= fh)) {
      if (out++ < 4)
        std::fprintf(stderr, "%s[%zu]: card 0x%04X (%.9g), host %.12g +- %.3g\n", what.c_str(), at, got, double(fg),
                     exact, err);
    }
  }
  void close(Tally& t, const std::string& what) {
    std::printf("%s: %zu values, %zu fixed to one word, %zu between two\n", what.c_str(), n, n - open, open);
    t.fail(what, out, n);
  }
};

// ---------------------------------------------------------------------------------------------------------------
// the tower's index helpers, from vision_utils.py

// get_vision_window_index for one image at spatial_merge_size 1: windows of `ws` x `ws` patches in row-major order,
// raster inside a window, the image padded on the right and below (a whole extra window when a side divides).
// `cu` gets the cumulative window lengths without the empty ones.
std::vector<uint32_t> window_index(uint32_t h, uint32_t w, uint32_t ws, std::vector<uint32_t>* cu) {
  const uint32_t nwh = (h + (ws - h % ws)) / ws, nww = (w + (ws - w % ws)) / ws;
  std::vector<uint32_t> idx;
  cu->assign(1, 0);
  for (uint32_t wy = 0; wy < nwh; ++wy)
    for (uint32_t wx = 0; wx < nww; ++wx) {
      for (uint32_t dy = 0; dy < ws; ++dy)
        for (uint32_t dx = 0; dx < ws; ++dx) {
          const uint32_t y = wy * ws + dy, x = wx * ws + dx;
          if (y < h && x < w) idx.push_back(y * w + x);
        }
      if (idx.size() != cu->back()) cu->push_back(uint32_t(idx.size()));
    }
  return idx;
}
// _interpolation_axis_taps_weights, bilinear, align_corners False, padding "zeros": the two taps of target `index`
// on an axis of `size` positions into a table side of `side`.
void axis_taps(uint32_t index, uint32_t size, uint32_t side, uint32_t taps[2], float weights[2]) {
  const float src = sub(quo(mul(add(float(index), 0.5f), float(side)), float(size)), 0.5f);
  const float fl = std::floor(src);
  for (int o = 0; o < 2; ++o) {
    const int raw = int(fl) + o;
    taps[o] = uint32_t(std::clamp(raw, 0, int(side) - 1));
    const float distance = std::fabs(sub(sub(src, fl), float(o)));
    const float wgt = std::max(sub(1.0f, distance), 0.0f);
    weights[o] = (raw >= 0 && raw <= int(side) - 1) ? wgt : mul(wgt, 0.0f);
  }
}
// get_vision_interpolation_indices_and_weights(grid, side, spatial_merge_size 1) for one image whose grid_thw row is
// (1, heights, widths): patch `within` is (row, col) = (within / widths, within % widths), the row axis resampled
// over `heights` and the column axis over `widths`; taps in (h tap, w tap) order.
void interp(uint32_t heights, uint32_t widths, uint32_t side, std::vector<uint32_t>* idx, std::vector<float>* wt) {
  const uint32_t n = heights * widths;
  idx->resize(size_t(n) * 4);
  wt->resize(size_t(n) * 4);
  for (uint32_t within = 0; within < n; ++within) {
    uint32_t ht[2], wtap[2];
    float hw[2], ww[2];
    axis_taps(within / widths, heights, side, ht, hw);
    axis_taps(within % widths, widths, side, wtap, ww);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        (*idx)[size_t(within) * 4 + a * 2 + b] = ht[a] * side + wtap[b];
        (*wt)[size_t(within) * 4 + a * 2 + b] = mul(hw[a], ww[b]);
      }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// the quantised linears

// fp16 words for a group's scale and minimum: ordinary ones, and every `step`-th group one of the extremes (the
// smallest subnormal, the largest subnormal, the largest finite, zero; for the minimum also -0 and the most negative).
std::vector<uint16_t> scale_words(std::mt19937& rng, size_t n) {
  std::uniform_real_distribution<float> u(1e-4f, 5e-2f);
  const uint16_t extreme[] = {0x0001, 0x03FF, 0x7BFF, 0x0000, 0x0400};
  std::vector<uint16_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = i % 7 == 3 ? extreme[(i / 7) % 5] : f32_to_f16_rne(u(rng));
  return v;
}
std::vector<uint16_t> min_words(std::mt19937& rng, size_t n) {
  std::uniform_real_distribution<float> u(-0.5f, 0.05f);
  const uint16_t extreme[] = {0x8000, 0xFBFF, 0x7BFF, 0x0000, 0x8001, 0x0001};
  std::vector<uint16_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = i % 5 == 2 ? extreme[(i / 5) % 6] : f32_to_f16_rne(u(rng));
  return v;
}

void dequant_q4(Dev& dev, l0::Module& mod, Tally& t, uint32_t N, uint32_t K, uint32_t n_off, uint32_t ld_n,
                uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> packed(size_t(N) * K / 2);
  for (auto& b : packed) b = uint8_t(rng());
  // an all-zero and an all-15 group: a zero span and the widest one
  std::fill(packed.begin(), packed.begin() + 16, uint8_t(0));
  std::fill(packed.begin() + 16, packed.begin() + 32, uint8_t(0xFF));
  const std::vector<uint16_t> sc = scale_words(rng, size_t(N) * K / 32), mn = min_words(rng, sc.size());
  std::vector<uint16_t> want(size_t(K) * ld_n, kFill16);
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t k = 0; k < K; ++k) {
      const uint8_t b = packed[size_t(n) * (K / 2) + k / 2];
      const float q = float(k % 2 ? b >> 4 : b & 0x0F);
      const size_t g = size_t(n) * (K / 32) + k / 32;
      // q * scale is exact in fp32 (4 bits by 11), so the sum is the expression's one rounding
      want[size_t(k) * ld_n + n_off + n] = f32_to_bf16(add(mul(q, f16_to_f32(sc[g])), f16_to_f32(mn[g])));
    }
  void* d_out = dev.filled(want.size() * 2, kFill);
  l0::Kernel k = mod.kernel("muse_vis_dequant_q4");
  k.group_size(16, 16, 1);
  k.arg_ptr(0, dev.up(packed));
  k.arg_ptr(1, dev.up(sc));
  k.arg_ptr(2, dev.up(mn));
  k.arg_ptr(3, d_out);
  k.arg(4, N);
  k.arg(5, K);
  k.arg(6, n_off);
  k.arg(7, ld_n);
  dev.run(k, N / 32, K / 32);
  same(t, dev.down<uint16_t>(d_out, want.size()), want,
       "dequant_q4 N " + std::to_string(N) + " K " + std::to_string(K) + " at column " + std::to_string(n_off));
  dev.release();
}

void dequant_i8(Dev& dev, l0::Module& mod, Tally& t, uint32_t N, uint32_t K, uint32_t n_off, uint32_t ld_n,
                uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<int8_t> w(size_t(N) * K);
  for (auto& b : w) b = int8_t(rng());   // -128 included
  std::fill(w.begin(), w.begin() + 32, int8_t(0));
  const std::vector<uint16_t> sc = scale_words(rng, size_t(N) * K / 32);
  std::vector<uint16_t> want(size_t(K) * ld_n, kFill16);
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t k = 0; k < K; ++k)
      want[size_t(k) * ld_n + n_off + n] =
          f32_to_bf16(mul(float(w[size_t(n) * K + k]), f16_to_f32(sc[size_t(n) * (K / 32) + k / 32])));
  void* d_out = dev.filled(want.size() * 2, kFill);
  l0::Kernel k = mod.kernel("muse_vis_dequant_i8");
  k.group_size(16, 16, 1);
  k.arg_ptr(0, dev.up(w));
  k.arg_ptr(1, dev.up(sc));
  k.arg_ptr(2, d_out);
  k.arg(3, N);
  k.arg(4, K);
  k.arg(5, n_off);
  k.arg(6, ld_n);
  dev.run(k, N / 32, K / 32);
  same(t, dev.down<uint16_t>(d_out, want.size()), want,
       "dequant_i8 N " + std::to_string(N) + " K " + std::to_string(K) + " at column " + std::to_string(n_off));
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// the patch embedding's epilogue and the position table

// An image of grid_h x grid_w patches, embedded in chunks of `chunk` rows as the tower does.
void pos_embed(Dev& dev, l0::Module& mod, Tally& t, uint32_t grid_h, uint32_t grid_w, uint32_t chunk) {
  std::mt19937 rng(grid_h * 131u + grid_w);
  const uint32_t n = grid_h * grid_w;
  std::vector<uint32_t> idx;
  std::vector<float> wt;
  // the embedder passes grid_thw[:, [0, 2, 1]]: the helper's heights are the image's columns
  interp(grid_w, grid_h, kSide, &idx, &wt);
  const std::vector<uint16_t> table = normal_bf16(rng, size_t(kSide) * kSide * kVisH, 0.5f);
  const std::vector<float> c = normal_f32(rng, size_t(n) * kVisH, 1.0f);
  std::vector<uint16_t> want(size_t(n + 2) * kVisH, kFill16);
  for (uint32_t p = 0; p < n; ++p)
    for (uint32_t col = 0; col < kVisH; ++col) {
      float pe = 0.0f;
      for (int tap = 0; tap < 4; ++tap) {
        const float row = bf16_to_f32(table[size_t(idx[size_t(p) * 4 + tap]) * kVisH + col]);
        const float term = mul(row, wt[size_t(p) * 4 + tap]);
        pe = tap ? add(pe, term) : term;
      }
      want[size_t(p) * kVisH + col] = f32_to_bf16(add(rf(c[size_t(p) * kVisH + col]), rf(pe)));
    }
  void* d_out = dev.filled(want.size() * 2, kFill);
  void* d_table = dev.up(table);
  void* d_idx = dev.up(idx);
  void* d_wt = dev.up(wt);
  void* d_c = dev.alloc(size_t(std::min(chunk, n)) * kVisH * 4);
  l0::Kernel k = mod.kernel("muse_vis_pos_embed");
  k.group_size(256);
  for (uint32_t r0 = 0; r0 < n; r0 += chunk) {
    const uint32_t r = std::min(chunk, n - r0);
    dev.put(d_c, std::vector<float>(c.begin() + size_t(r0) * kVisH, c.begin() + size_t(r0 + r) * kVisH));
    k.arg_ptr(0, d_c);
    k.arg(1, kVisH);
    k.arg_ptr(2, d_table);
    k.arg_ptr(3, d_idx);
    k.arg_ptr(4, d_wt);
    k.arg_ptr(5, d_out);
    k.arg(6, r0);
    dev.run(k, r);
  }
  same(t, dev.down<uint16_t>(d_out, want.size()), want,
       "pos_embed " + std::to_string(grid_h) + " x " + std::to_string(grid_w));
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// moves

void gather(Dev& dev, l0::Module& mod, Tally& t, uint32_t grid_h, uint32_t grid_w) {
  const uint32_t n = grid_h * grid_w;
  std::vector<uint32_t> cu;
  const std::vector<uint32_t> win = window_index(grid_h, grid_w, kSide, &cu);
  CHECK_EQ(win.size(), size_t(n));
  std::vector<uint32_t> rev(n);   // argsort(window_index)
  for (uint32_t i = 0; i < n; ++i) rev[win[i]] = i;
  std::vector<uint16_t> src(size_t(n) * kVisH);
  for (uint32_t r = 0; r < n; ++r)
    for (uint32_t c = 0; c < kVisH; ++c) src[size_t(r) * kVisH + c] = word(r, c);
  void* d_src = dev.up(src);
  l0::Kernel k = mod.kernel("muse_vis_gather");
  k.group_size(256);
  int pass = 0;
  const std::vector<uint32_t>* const orders[] = {&win, &rev};
  for (const std::vector<uint32_t>* index : orders) {
    std::vector<uint16_t> want(size_t(n + 1) * kVisH, kFill16);
    for (uint32_t r = 0; r < n; ++r)
      std::copy(src.begin() + size_t((*index)[r]) * kVisH, src.begin() + size_t((*index)[r] + 1) * kVisH,
                want.begin() + size_t(r) * kVisH);
    void* d_dst = dev.filled(want.size() * 2, kFill);
    k.arg_ptr(0, d_src);
    k.arg_ptr(1, dev.up(*index));
    k.arg_ptr(2, d_dst);
    dev.run(k, n);
    same(t, dev.down<uint16_t>(d_dst, want.size()), want,
         std::string(pass++ ? "gather back to raster " : "gather into windows ") + std::to_string(grid_h) + " x " +
             std::to_string(grid_w));
  }
  dev.release();
}

void pixel_shuffle(Dev& dev, l0::Module& mod, Tally& t, uint32_t grid_h, uint32_t grid_w) {
  const uint32_t n = grid_h * grid_w, tokens = n / (kMerge * kMerge);
  std::vector<uint16_t> src(size_t(n) * kVisH);
  for (uint32_t r = 0; r < n; ++r)
    for (uint32_t c = 0; c < kVisH; ++c) src[size_t(r) * kVisH + c] = word(r, c, 7);
  // get_vision_pixel_shuffle_index: arange(h * w).view(h / 2, 2, w / 2, 2).permute(0, 2, 1, 3)
  std::vector<uint32_t> perm;
  for (uint32_t bh = 0; bh < grid_h / 2; ++bh)
    for (uint32_t bw = 0; bw < grid_w / 2; ++bw)
      for (uint32_t i = 0; i < 2; ++i)
        for (uint32_t j = 0; j < 2; ++j) perm.push_back((2 * bh + i) * grid_w + 2 * bw + j);
  // view(-1, 4, dim).permute(0, 2, 1).reshape(-1, 4 * dim)
  std::vector<uint16_t> want(size_t(tokens + 1) * kVisH * 4, kFill16);
  for (uint32_t tok = 0; tok < tokens; ++tok)
    for (uint32_t d = 0; d < kVisH; ++d)
      for (uint32_t e = 0; e < 4; ++e)
        want[(size_t(tok) * kVisH + d) * 4 + e] = src[size_t(perm[size_t(tok) * 4 + e]) * kVisH + d];
  void* d_dst = dev.filled(want.size() * 2, kFill);
  l0::Kernel k = mod.kernel("muse_vis_pixel_shuffle");
  k.group_size(256);
  k.arg_ptr(0, dev.up(src));
  k.arg_ptr(1, d_dst);
  k.arg(2, grid_w);
  dev.run(k, tokens);
  same(t, dev.down<uint16_t>(d_dst, want.size()), want,
       "pixel_shuffle " + std::to_string(grid_h) + " x " + std::to_string(grid_w));
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// q, k, v with the bias and the rotary embedding

void qkv_rope(Dev& dev, l0::Module& mod, Tally& t, uint32_t grid_h, uint32_t grid_w, uint32_t chunk) {
  std::mt19937 rng(grid_h * 977u + grid_w);
  const uint32_t n = grid_h * grid_w, rows_total = (n + 255) / 256 * 256, qkv_n = 3 * kVisH;
  std::vector<uint32_t> cu;
  const std::vector<uint32_t> win = window_index(grid_h, grid_w, kSide, &cu);
  // get_vision_position_ids gives (h, w) in raster order; the tower flips it, adds 1 and takes it in window order
  std::vector<uint32_t> pos_wh(size_t(n) * 2);
  for (uint32_t p = 0; p < n; ++p) {
    pos_wh[size_t(p) * 2 + 0] = win[p] % grid_w + 1;
    pos_wh[size_t(p) * 2 + 1] = win[p] / grid_w + 1;
  }
  // compute_axial_rope_parameters: 1 / theta^(arange(0, 48, 2) / 48), theta 10000
  std::vector<float> inv(kVisHd / 4);
  for (uint32_t i = 0; i < inv.size(); ++i) inv[i] = 1.0f / std::pow(10000.0f, float(2 * i) / float(kHalf));
  std::vector<float> c = normal_f32(rng, size_t(n) * qkv_n, 2.0f);
  std::fill(c.begin(), c.begin() + qkv_n, 0.0f);   // row 0: the bias alone
  const std::vector<uint16_t> bias = normal_bf16(rng, qkv_n, 0.5f), bias_zero(qkv_n, 0);
  const size_t plane = size_t(rows_total) * kVisHd;
  void* d_qkv = dev.filled(3 * kHeads * plane * 2, kFill);
  void* d_c = dev.alloc(size_t(std::min(chunk, n)) * qkv_n * 4);
  void* d_inv = dev.up(inv);
  void* d_pos = dev.up(pos_wh);
  l0::Kernel k = mod.kernel("muse_vis_qkv_rope");
  k.group_size(192);
  int pass = 0;
  const std::vector<uint16_t>* const biases[] = {&bias, &bias_zero};
  for (const std::vector<uint16_t>* b : biases) {
    void* d_bias = dev.up(*b);
    for (uint32_t r0 = 0; r0 < n; r0 += chunk) {
      const uint32_t r = std::min(chunk, n - r0);
      dev.put(d_c, std::vector<float>(c.begin() + size_t(r0) * qkv_n, c.begin() + size_t(r0 + r) * qkv_n));
      k.arg_ptr(0, d_c);
      k.arg(1, qkv_n);
      k.arg_ptr(2, d_bias);
      k.arg_ptr(3, d_inv);
      k.arg_ptr(4, d_pos);
      k.arg_ptr(5, d_qkv);
      k.arg(6, r0);
      k.arg(7, rows_total);
      dev.run(k, r);
    }
    const std::vector<uint16_t> got = dev.down<uint16_t>(d_qkv, 3 * kHeads * plane);
    const std::string tag = std::string(pass++ ? "qkv_rope, zero bias, " : "qkv_rope ") + std::to_string(grid_h) +
                            " x " + std::to_string(grid_w);
    Interval rot;
    std::vector<uint16_t> v_got, v_want, pad_got;
    for (uint32_t h = 0; h < kHeads; ++h)
      for (uint32_t p = 0; p < rows_total; ++p) {
        for (uint32_t which = 0; which < 3; ++which) {
          const size_t o = ((size_t(which) * kHeads + h) * rows_total + p) * kVisHd;
          if (p >= n) {   // rows past the image stay as they were
            pad_got.insert(pad_got.end(), got.begin() + o, got.begin() + o + kVisHd);
            continue;
          }
          const float* crow = c.data() + size_t(p) * qkv_n + which * kVisH + h * kVisHd;
          const uint16_t* brow = b->data() + which * kVisH + h * kVisHd;
          if (which == 2) {
            for (uint32_t d = 0; d < kVisHd; ++d) {
              v_got.push_back(got[o + d]);
              v_want.push_back(f32_to_bf16(add(crow[d], bf16_to_f32(brow[d]))));
            }
            continue;
          }
          for (uint32_t j = 0; j < kHalf; ++j) {
            // the angles of dims 0..23 follow the column, 24..47 the row; the second half of the head repeats them
            const float angle = j < 24 ? mul(float(pos_wh[size_t(p) * 2]), inv[j])
                                       : mul(float(pos_wh[size_t(p) * 2 + 1]), inv[j - 24]);
            const double cs = std::cos(double(angle)), sn = std::sin(double(angle));
            const double x1 = rf(add(crow[j], bf16_to_f32(brow[j])));
            const double x2 = rf(add(crow[j + kHalf], bf16_to_f32(brow[j + kHalf])));
            // q cos + rotate_half(q) sin, rotate_half(q) = (-x2, x1). Error: cos or sin 4 ulp, each product and the
            // sum half an ulp: under 6 ulp of fp32 on |x1 cos| + |x2 sin|; kTransRel is 8.
            const double err = kTransRel * (std::fabs(x1 * cs) + std::fabs(x2 * sn)) + 1e-40;
            rot.check(got[o + j], x1 * cs - x2 * sn, err, tag, o + j);
            rot.check(got[o + j + kHalf], x2 * cs + x1 * sn, err, tag, o + j + kHalf);
          }
        }
      }
    rot.close(t, tag + " q and k");
    same(t, v_got, v_want, tag + " v");
    same(t, pad_got, std::vector<uint16_t>(pad_got.size(), kFill16), tag + " rows past the image");
  }
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// norms

// grid rows for a norm: values k * 2^e, |k| <= kmax (muse_kref::grid_row), as the fp32 a GEMM leaves; `nudge` moves
// every value off its bf16 word by 2^-10 of itself, which the kernel's rounding of its input takes back.
std::vector<float> grid_f32(std::mt19937& rng, size_t n, int e, int kmax, bool nudge) {
  std::vector<float> v = widen(grid_row(rng, n, e, kmax));
  if (nudge)
    for (auto& x : v) x = mul(x, 1.0f + 0x1p-10f);
  return v;
}

void rms_norm(Dev& dev, l0::Module& mod, Tally& t) {
  std::mt19937 rng(41);
  const uint32_t n = kTextH;
  const int kmax = grid_kmax(n);
  struct Row {
    int e;
    bool nudge;
  };
  // 2^-9 and 2^-12 put mean(x^2) beside and below eps; the last three rows are zero, one value, and a constant
  const Row rows[] = {{0, false}, {0, true}, {-4, false}, {6, true}, {-9, false}, {-12, true}, {-30, false},
                      {0, false},  {0, false}, {0, false}};
  const uint32_t R = uint32_t(std::size(rows));
  for (const float eps : {kRmsEps, 1e-6f}) {
    std::vector<float> c(size_t(R) * n);
    std::vector<uint16_t> want(size_t(R + 1) * n, kFill16);
    bool exact = true;
    for (uint32_t r = 0; r < R; ++r) {
      std::vector<float> row = grid_f32(rng, n, rows[r].e, kmax, rows[r].nudge);
      if (r == R - 3) std::fill(row.begin(), row.end(), 0.0f);
      if (r == R - 2) {
        std::fill(row.begin(), row.end(), 0.0f);
        row[4321] = -3.0f;
      }
      if (r == R - 1) std::fill(row.begin(), row.end(), 0.75f);
      std::copy(row.begin(), row.end(), c.begin() + size_t(r) * n);
      std::vector<float> x(n);
      for (uint32_t i = 0; i < n; ++i) x[i] = rf(row[i]);
      const std::vector<float> y = norm_plain(x, eps, &exact);
      for (uint32_t i = 0; i < n; ++i) want[size_t(r) * n + i] = f32_to_bf16(y[i]);
    }
    CHECK(exact);   // every row's sum of squares is free of the order
    void* d_out = dev.filled(want.size() * 2, kFill);
    l0::Kernel k = mod.kernel("muse_vis_rms_norm");
    k.group_size(256);
    k.arg_ptr(0, dev.up(c));
    k.arg(1, n);
    k.arg_ptr(2, d_out);
    k.arg(3, n);
    k.arg(4, eps);
    dev.run(k, R);
    same(t, dev.down<uint16_t>(d_out, want.size()), want, "rms_norm eps " + std::to_string(eps));
  }
  dev.release();
}

// nn.LayerNorm(1536, eps 1e-5) on rows k * 2^e whose k sum to 1536 * c, so the mean c * 2^e, every x - mean and the
// sum of their squares are exact: the row's result does not depend on how the two sums are taken.
void layer_norm(Dev& dev, Tally& t) {
  l0::Module mod(dev.ctx, kernels::path("vis_ln_1536"));
  std::mt19937 rng(43);
  const uint32_t n = kVisH;
  const int kmax = 90;
  struct Row {
    int e, c;
  };
  const Row rows[] = {{0, 0}, {0, 3}, {-3, -7}, {-9, 1}, {-12, 0}, {5, 6}, {0, 0}, {0, 0}};
  const uint32_t R = uint32_t(std::size(rows));
  const std::vector<uint16_t> w = normal_bf16(rng, n, 1.0f), b = normal_bf16(rng, n, 0.3f);
  std::vector<uint16_t> x(size_t(R) * n), want(size_t(R + 1) * n, kFill16);
  for (uint32_t r = 0; r < R; ++r) {
    std::uniform_int_distribution<int> d(-kmax, kmax);
    std::vector<int> kv(n);
    long sum = 0;
    for (auto& v : kv) sum += (v = d(rng));
    long rest = long(n) * rows[r].c - sum;   // moved onto the values one unit at a time
    for (uint32_t i = 0; rest != 0; i = (i + 1) % n) {
      const int step = rest > 0 ? 1 : -1;
      if (std::abs(kv[i] + step) <= kmax) {
        kv[i] += step;
        rest -= step;
      }
    }
    if (r == R - 2) std::fill(kv.begin(), kv.end(), 0);    // a zero row: the bias
    if (r == R - 1) std::fill(kv.begin(), kv.end(), 37);   // a constant row: variance 0, the bias again
    std::vector<float> xf(n);
    for (uint32_t i = 0; i < n; ++i) {
      xf[i] = std::ldexp(float(kv[i]), rows[r].e);
      x[size_t(r) * n + i] = f32_to_bf16(xf[i]);
      CHECK(bf16_to_f32(x[size_t(r) * n + i]) == xf[i]);
    }
    double s = 0;
    for (float v : xf) s += v;   // integers of one scale: exact
    const float mean = quo(float(s), float(n));
    std::vector<float> dv(n);
    for (uint32_t i = 0; i < n; ++i) dv[i] = sub(xf[i], mean);
    const Sum q = sum_sq(dv);
    CHECK(q.exact);
    CHECK(double(mean) * n == s);
    const float rstd = 1.0f / std::sqrt(add(quo(q.f(), float(n)), 1e-5f));
    for (uint32_t i = 0; i < n; ++i)
      want[size_t(r) * n + i] =
          f32_to_bf16(add(mul(mul(dv[i], rstd), bf16_to_f32(w[i])), bf16_to_f32(b[i])));
  }
  void* d_y = dev.filled(want.size() * 2, kFill);
  l0::Kernel k = mod.kernel("vis_ln");
  k.group_size(128);
  k.arg_ptr(0, dev.up(x));
  k.arg_ptr(1, dev.up(w));
  k.arg_ptr(2, dev.up(b));
  k.arg_ptr(3, d_y);
  dev.run(k, R);
  same(t, dev.down<uint16_t>(d_y, want.size()), want, "vis_ln_1536");
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// the GEMM epilogues the tower uses

void epilogues(Dev& dev, Tally& t) {
  std::mt19937 rng(47);
  const uint32_t R = 9;
  {
    const uint32_t n = kVisH;
    l0::Module mod(dev.ctx, kernels::path("vis_epi_resid"));
    const std::vector<float> c = normal_f32(rng, size_t(R) * n, 2.0f);
    const std::vector<uint16_t> bias = normal_bf16(rng, n, 0.5f), y = normal_bf16(rng, size_t(R) * n, 3.0f);
    std::vector<uint16_t> want(size_t(R + 1) * n, kFill16);
    for (uint32_t r = 0; r < R; ++r)
      for (uint32_t i = 0; i < n; ++i)
        want[size_t(r) * n + i] = f32_to_bf16(
            add(bf16_to_f32(y[size_t(r) * n + i]), rf(add(c[size_t(r) * n + i], bf16_to_f32(bias[i])))));
    std::vector<uint16_t> y0(want.size(), kFill16);
    std::copy(y.begin(), y.end(), y0.begin());
    void* d_y = dev.up(y0);
    l0::Kernel k = mod.kernel("vis_epi");
    k.group_size(256);
    k.arg_ptr(0, dev.up(c));
    k.arg(1, n);
    k.arg_ptr(2, dev.up(bias));
    k.arg_ptr(3, d_y);
    k.arg(4, n);
    k.arg(5, n);
    dev.run(k, R);
    same(t, dev.down<uint16_t>(d_y, want.size()), want, "vis_epi_resid");
    dev.release();
  }
  for (const uint32_t n : {8960u, 4096u}) {   // fc1's width and the adapter's
    l0::Module mod(dev.ctx, kernels::path("vis_epi_gelu_erf"));
    std::vector<float> c = normal_f32(rng, size_t(R) * n, 1.5f);
    for (uint32_t i = 0; i < n; ++i) {
      c[i] = 0.0f;                                      // row 0: the bias alone
      c[size_t(1) * n + i] = float(int(i % 41) - 20);   // row 1: -20 .. 20, both tails of erf
    }
    std::vector<uint16_t> bias = normal_bf16(rng, n, 0.5f);
    if (n == 4096) std::fill(bias.begin(), bias.end(), uint16_t(0));   // the adapter's Linears have no bias
    void* d_y = dev.filled(size_t(R + 1) * n * 2, kFill);
    l0::Kernel k = mod.kernel("vis_epi");
    k.group_size(256);
    k.arg_ptr(0, dev.up(c));
    k.arg(1, n);
    k.arg_ptr(2, dev.up(bias));
    k.arg_ptr(3, d_y);
    k.arg(4, n);
    k.arg(5, n);
    dev.run(k, R);
    const std::vector<uint16_t> got = dev.down<uint16_t>(d_y, size_t(R + 1) * n);
    const std::string tag = "vis_epi_gelu_erf width " + std::to_string(n);
    Interval iv;
    for (uint32_t r = 0; r < R; ++r)
      for (uint32_t i = 0; i < n; ++i) {
        const float h = rf(add(c[size_t(r) * n + i], bf16_to_f32(bias[i])));
        const double e = std::erf(double(mul(h, 0.7071067811865476f)));
        const double exact = 0.5 * double(h) * (1.0 + e);
        // erf 16 ulp of a value below 1 (2^-20), the sum 1 + erf and the product one rounding each
        const double err = std::fabs(0.5 * double(h)) * (0x1p-20 + 0x1p-23) + 0x1p-23 * std::fabs(exact) + 1e-40;
        iv.check(got[size_t(r) * n + i], exact, err, tag, size_t(r) * n + i);
      }
    iv.close(t, tag);
    same(t, std::vector<uint16_t>(got.begin() + size_t(R) * n, got.end()), std::vector<uint16_t>(n, kFill16),
         tag + " row past the chunk");
    dev.release();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// attention

// Each key carries a +-B pattern over the 96 dims and a query carries its key's pattern, so its score at that key
// is 96 B^2 and at every other key at most (96 - gap) B^2: in the kernel's log2 units the others sit more than 150
// below and their weights are exact zeros in fp32. The softmax is then one key and the output that key's v, word for
// word. Windows: the keys of every window repeat the same patterns with other v, so a launch that read a key outside
// its window would mix two v.
struct Code {
  uint64_t lo, hi;   // 96 sign bits
};
Code code_of(uint32_t head, uint32_t key) {
  return {uint64_t(mix(head, key, 1)) | uint64_t(mix(head, key, 2)) << 32, uint64_t(mix(head, key, 3))};
}
int code_dot(const Code& a, const Code& b) {
  return int(kVisHd) - 2 * (std::popcount(a.lo ^ b.lo) + std::popcount(uint32_t(a.hi ^ b.hi)));
}
void put_code(std::vector<uint16_t>& qkv, size_t at, const Code& c, float mag) {
  for (uint32_t d = 0; d < kVisHd; ++d) {
    const bool neg = d < 64 ? (c.lo >> d) & 1 : (c.hi >> (d - 64)) & 1;
    qkv[at + d] = f32_to_bf16(neg ? -mag : mag);
  }
}

void flash_attn(Dev& dev, Tally& t, uint32_t grid_h, uint32_t grid_w) {
  l0::Module mod(dev.ctx, kernels::path("vis_flash_attn_hd96"));
  const uint32_t n = grid_h * grid_w, rows_total = (n + 255) / 256 * 256;
  const size_t plane = size_t(rows_total) * kVisHd;
  const float scale_log2 = float(1.0 / std::sqrt(double(kVisHd)) * 1.4426950408889634);
  const float mag = 8.0f;
  std::vector<uint32_t> cu;
  window_index(grid_h, grid_w, kSide, &cu);
  const std::vector<uint32_t> whole = {0, n};
  l0::Kernel k = mod.kernel("vis_flash_attn");
  k.group_size(64);
  auto launch = [&](void* d_qkv, void* d_out, uint32_t seg0, uint32_t len) {
    k.arg_ptr(0, d_qkv);
    k.arg_ptr(1, d_out);
    k.arg(2, seg0);
    k.arg(3, len);
    k.arg(4, rows_total);
    k.arg(5, scale_log2);
    dev.run(k, (len + 31) / 32, kHeads);
  };
  for (int windowed = 1; windowed >= 0; --windowed) {
    const std::vector<uint32_t>& seg = windowed ? cu : whole;
    const std::string tag = std::string(windowed ? "flash attention, windows of " : "flash attention, whole image ") +
                            std::to_string(grid_h) + " x " + std::to_string(grid_w);
    // --- one key a query
    std::vector<uint16_t> qkv(3 * kHeads * plane, 0x7FC0);   // NaN wherever no row is written: never read
    std::vector<uint16_t> want(size_t(rows_total) * kVisH, kFill16);
    int worst = -int(kVisHd);
    for (uint32_t h = 0; h < kHeads; ++h)
      for (size_t s = 0; s + 1 < seg.size(); ++s) {
        const uint32_t seg0 = seg[s], len = seg[s + 1] - seg0;
        std::vector<Code> codes(len);
        for (uint32_t i = 0; i < len; ++i) codes[i] = code_of(h, i);
        for (uint32_t i = 0; i < len; ++i) {
          const uint32_t target = (i * 7 + 3 + h) % len;
          put_code(qkv, (size_t(h) * rows_total + seg0 + i) * kVisHd, codes[target], mag);
          put_code(qkv, (size_t(kHeads + h) * rows_total + seg0 + i) * kVisHd, codes[i], mag);
          for (uint32_t d = 0; d < kVisHd; ++d)
            qkv[(size_t(2 * kHeads + h) * rows_total + seg0 + i) * kVisHd + d] = word(seg0 + i, h, d);
          for (uint32_t d = 0; d < kVisHd; ++d)
            want[size_t(seg0 + i) * kVisH + h * kVisHd + d] = word(seg0 + target, h, d);
          for (uint32_t j = 0; j < len; ++j)
            if (j != target) worst = std::max(worst, code_dot(codes[target], codes[j]));
        }
      }
    // the nearest other key, in the kernel's exponent
    CHECK(double(int(kVisHd) - worst) * mag * mag * scale_log2 > 160.0);
    void* d_qkv = dev.up(qkv);
    void* d_out = dev.filled(want.size() * 2, kFill);
    for (size_t s = 0; s + 1 < seg.size(); ++s) launch(d_qkv, d_out, seg[s], seg[s + 1] - seg[s]);
    same(t, dev.down<uint16_t>(d_out, want.size()), want, tag + ", one key a query");
    // --- every key alike: k = 0, so every weight is 1 and the output the mean of v. v on a grid: the sum is exact;
    // times 1 / n or over n differ by an fp32 rounding unless n is a power of two, so the bound is 2 ulp of fp32.
    std::mt19937 rng(n + uint32_t(windowed));
    std::fill(qkv.begin(), qkv.end(), uint16_t(0x7FC0));
    Interval iv;
    std::vector<double> mean(size_t(rows_total) * kVisH, 0.0);
    for (uint32_t h = 0; h < kHeads; ++h)
      for (size_t s = 0; s + 1 < seg.size(); ++s) {
        const uint32_t seg0 = seg[s], len = seg[s + 1] - seg0;
        const std::vector<uint16_t> v = grid_row(rng, size_t(len) * kVisHd, -4, 127);
        const std::vector<uint16_t> q = normal_bf16(rng, size_t(len) * kVisHd, 1.0f);
        std::vector<double> sum(kVisHd, 0.0);
        for (uint32_t i = 0; i < len; ++i)
          for (uint32_t d = 0; d < kVisHd; ++d) {
            qkv[(size_t(h) * rows_total + seg0 + i) * kVisHd + d] = q[size_t(i) * kVisHd + d];
            qkv[(size_t(kHeads + h) * rows_total + seg0 + i) * kVisHd + d] = 0;
            qkv[(size_t(2 * kHeads + h) * rows_total + seg0 + i) * kVisHd + d] = v[size_t(i) * kVisHd + d];
            sum[d] += bf16_to_f32(v[size_t(i) * kVisHd + d]);
          }
        for (uint32_t i = 0; i < len; ++i)
          for (uint32_t d = 0; d < kVisHd; ++d) mean[size_t(seg0 + i) * kVisH + h * kVisHd + d] = sum[d] / len;
      }
    dev.put(d_qkv, qkv);
    void* d_out2 = dev.filled(want.size() * 2, kFill);
    for (size_t s = 0; s + 1 < seg.size(); ++s) launch(d_qkv, d_out2, seg[s], seg[s + 1] - seg[s]);
    const std::vector<uint16_t> got = dev.down<uint16_t>(d_out2, want.size());
    for (uint32_t r = 0; r < n; ++r)
      for (uint32_t col = 0; col < kVisH; ++col) {
        const double m = mean[size_t(r) * kVisH + col];
        iv.check(got[size_t(r) * kVisH + col], m, 0x1p-22 * std::fabs(m) + 1e-40, tag, size_t(r) * kVisH + col);
      }
    iv.close(t, tag + ", every key alike");
    same(t, std::vector<uint16_t>(got.begin() + size_t(n) * kVisH, got.end()),
         std::vector<uint16_t>(size_t(rows_total - n) * kVisH, kFill16), tag + ", rows past the image");
    dev.release();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// argmax over the text vocabulary

// The first index of the largest value, a NaN never taken (argmax.cl's comparator; torch.argmax on rows without NaN).
uint32_t argmax_ref(const float* row, uint32_t n) {
  float bv = -std::numeric_limits<float>::infinity();
  uint32_t bi = 0x7FFFFFFFu;
  for (uint32_t i = 0; i < n; ++i)
    if (row[i] > bv || (row[i] == bv && i < bi)) {
      bv = row[i];
      bi = i;
    }
  return bi;
}

void argmax(Dev& dev, Tally& t) {
  const uint32_t V = kVocab, groups = (V + 1023) / 1024, kMax = 16;
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  std::mt19937 rng(53);
  std::vector<float> logits = normal_f32(rng, size_t(kMax) * V, 3.0f);
  auto row = [&](uint32_t m) { return logits.data() + size_t(m) * V; };
  row(0)[V - 1] = 50.0f;                                             // the last id
  row(1)[5] = row(1)[V - 49] = 50.0f;                                // a tie between the first and the last group
  row(2)[1023] = row(2)[1024] = 50.0f;                               // a tie across two groups
  row(3)[4096 + 300] = row(3)[4096 + 44] = 50.0f;                    // a tie inside a group, the later lane first
  row(4)[700] = row(4)[700 + 256] = 50.0f;                           // a tie on one lane of a group
  std::fill(row(5), row(5) + V, -inf);                               // nothing but -inf: id 0
  for (uint32_t i = 0; i < V; i += 97) row(6)[i] = nan;              // NaN among ordinary values
  row(7)[77] = inf;                                                  // +inf
  row(7)[76] = nan;
  row(8)[0] = 50.0f;                                                 // the first id
  std::fill(row(9), row(9) + V, 1.25f);                              // every value alike: id 0
  row(10)[V - 1] = row(10)[V - 2] = 50.0f;                           // a tie in the short last group
  std::fill(row(11), row(11) + V, -inf);
  row(11)[V - 1] = -1e30f;                                           // one finite value, at the end
  row(12)[201728] = 50.0f;                                           // the last group's first id
  row(13)[123456] = -0.0f;                                           // signed zeros tie: the lower id
  std::fill(row(13), row(13) + 123456, -5.0f);
  std::fill(row(13) + 123457, row(13) + V, -5.0f);
  row(13)[150000] = 0.0f;
  // rows 14 and 15 stay random
  void* d_logits = dev.alloc(size_t(kMax) * V * 4);
  void* d_part = dev.alloc(size_t(kMax) * groups * 2 * 4);
  l0::Module m1(dev.ctx, kernels::path("muse_argmax_stage1_M1"));
  l0::Module m2(dev.ctx, kernels::path("muse_argmax_stage2"));
  l0::Module m2w(dev.ctx, kernels::path("muse_argmax_stage2_W16"));
  l0::Kernel k1 = m1.kernel("argmax_stage1");
  k1.group_size(256);
  for (const uint32_t M : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 13u, 16u}) {
    // the list's first row is row 16 - M, so every row sits at several places
    const uint32_t r0 = kMax - M;
    const bool wide = M > 8;
    const uint32_t cur = wide ? 32 : 2, out = wide ? 48 : 10;
    dev.put(d_logits, std::vector<float>(row(r0), row(r0) + size_t(M) * V));
    std::vector<uint32_t> ctrl(512, 0xDEAD0000u);
    ctrl[0] = 1000;   // the position
    ctrl[1] = M;      // the rows
    void* d_ctrl = dev.up(ctrl);
    k1.arg_ptr(0, d_logits);
    k1.arg_ptr(1, d_part);
    dev.run(k1, groups, M);
    l0::Kernel k2 = (wide ? m2w : m2).kernel("argmax_stage2");
    k2.group_size(256);
    k2.arg_ptr(0, d_ctrl);
    k2.arg_ptr(1, d_part);
    dev.run(k2, 1, 1);
    std::vector<uint32_t> want = ctrl;
    for (uint32_t m = 0; m < M; ++m) want[out + m] = argmax_ref(row(r0 + m), V);
    want[cur] = want[out + M - 1];
    want[0] = 1000 + M;
    same(t, dev.down<uint32_t>(d_ctrl, ctrl.size()), want, "argmax, " + std::to_string(M) + " rows");
  }
  // one row alone, every row: the plain step's launch
  for (uint32_t r = 0; r < kMax; ++r) {
    dev.put(d_logits, std::vector<float>(row(r), row(r) + V));
    std::vector<uint32_t> ctrl(512, 0);
    ctrl[1] = 1;
    void* d_ctrl = dev.up(ctrl);
    k1.arg_ptr(0, d_logits);
    k1.arg_ptr(1, d_part);
    dev.run(k1, groups, 1);
    l0::Kernel k2 = m2.kernel("argmax_stage2");
    k2.group_size(256);
    k2.arg_ptr(0, d_ctrl);
    k2.arg_ptr(1, d_part);
    dev.run(k2, 1, 1);
    const std::vector<uint32_t> got = dev.down<uint32_t>(d_ctrl, 16);
    same(t, std::vector<uint32_t>{got[10]}, std::vector<uint32_t>{argmax_ref(row(r), V)},
         "argmax, row " + std::to_string(r) + " alone");
  }
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// the prompt pass's bf16 GEMM

// A and B hold small integers (times a power of two a row of A), so every partial sum of a dot product is an integer
// below 2^24 and the fp32 result is the exact sum in any order; its bf16 rounding is the output. 9 row blocks of 256:
// one more than a raster group of 8.
void pf_gemm(Dev& dev, Tally& t) {
  l0::Module mod(dev.ctx, kernels::path("pf_gemm_T0_B16_RG8"));
  std::mt19937 rng(59);
  const uint32_t M = 2304, K = 224, N = 768;
  std::uniform_int_distribution<int> d(-15, 15);
  std::vector<int> a(size_t(M) * K), b(size_t(K) * N);
  for (auto& v : a) v = d(rng);
  for (auto& v : b) v = d(rng);
  for (uint32_t k = 0; k < K; ++k) {
    a[size_t(3) * K + k] = 0;                    // a zero row
    a[size_t(257) * K + k] = k == 31 ? 1 : 0;    // one value: the row reads B's row 31
    a[size_t(2303) * K + k] = k == K - 1 ? -1 : 0;  // and the last row B's last
  }
  std::vector<uint16_t> ab(a.size()), bb(b.size()), want(size_t(M) * N);
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t k = 0; k < K; ++k)
      ab[size_t(m) * K + k] = f32_to_bf16(std::ldexp(float(a[size_t(m) * K + k]), int(m % 9) - 4));
  for (size_t i = 0; i < b.size(); ++i) bb[i] = f32_to_bf16(std::ldexp(float(b[i]), -3));
  std::vector<int> bt(b.size());   // [N][K] for the host's walk
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t n = 0; n < N; ++n) bt[size_t(n) * K + k] = b[size_t(k) * N + n];
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t n = 0; n < N; ++n) {
      int s = 0;   // at most 224 * 225: exact
      for (uint32_t k = 0; k < K; ++k) s += a[size_t(m) * K + k] * bt[size_t(n) * K + k];
      want[size_t(m) * N + n] = f32_to_bf16(std::ldexp(float(s), int(m % 9) - 4 - 3));
    }
  void* d_c = dev.filled(want.size() * 2, kFill);
  l0::Kernel k = mod.kernel("pf_gemm");
  k.group_size(512);
  k.arg_ptr(0, dev.up(ab));
  k.arg_ptr(1, dev.up(bb));
  k.arg_ptr(2, d_c);
  k.arg(3, M);
  k.arg(4, K);
  k.arg(5, N);
  k.arg(6, K);
  k.arg(7, N);
  k.arg(8, N);
  k.arg(9, uint64_t(0));
  k.arg(10, uint64_t(0));
  k.arg(11, uint64_t(0));
  dev.run(k, M / 256, N / 256);
  same(t, dev.down<uint16_t>(d_c, want.size()), want, "pf_gemm_T0_B16_RG8");
  dev.release();
}

}  // namespace

int main() {
  Dev dev;
  Tally t;
  {
    l0::Module mod(dev.ctx, kernels::path("vis_muse"));
    // a small matrix beside untouched columns, then the tower's shapes at the columns it writes: q | k | v into one
    // 4608-wide slab, proj, fc1 and fc2
    dequant_q4(dev, mod, t, 64, 96, 32, 160, 1);
    dequant_q4(dev, mod, t, kVisH, kVisH, 0, 3 * kVisH, 2);
    dequant_q4(dev, mod, t, kVisH, kVisH, kVisH, 3 * kVisH, 3);
    dequant_q4(dev, mod, t, kVisH, kVisH, 0, kVisH, 4);
    dequant_q4(dev, mod, t, 8960, kVisH, 0, 8960, 5);
    dequant_i8(dev, mod, t, 64, 96, 32, 160, 6);
    dequant_i8(dev, mod, t, kVisH, kVisH, 2 * kVisH, 3 * kVisH, 7);
    dequant_i8(dev, mod, t, kVisH, 8960, 0, kVisH, 8);
    // the table's own grid (every weight 1 or 0), a non-square image either way round, one tile, the narrowest
    // images, and one of two chunks
    pos_embed(dev, mod, t, 32, 32, 2048);
    pos_embed(dev, mod, t, 36, 38, 1000);
    pos_embed(dev, mod, t, 38, 36, 2048);
    pos_embed(dev, mod, t, 2, 2, 2048);
    pos_embed(dev, mod, t, 2, 74, 2048);
    pos_embed(dev, mod, t, 74, 2, 2048);
    pos_embed(dev, mod, t, 64, 64, 2048);
    const uint32_t grids[][2] = {{36, 38}, {38, 36}, {2, 2}, {32, 32}, {2, 74}, {64, 66}};
    for (const auto& g : grids) {
      gather(dev, mod, t, g[0], g[1]);
      pixel_shuffle(dev, mod, t, g[0], g[1]);
    }
    qkv_rope(dev, mod, t, 36, 38, 700);
    qkv_rope(dev, mod, t, 2, 130, 2048);   // the largest column position the tower's cap allows a 2-row image
    rms_norm(dev, mod, t);
  }
  layer_norm(dev, t);
  epilogues(dev, t);
  flash_attn(dev, t, 36, 38);
  flash_attn(dev, t, 2, 2);
  argmax(dev, t);
  pf_gemm(dev, t);
  return finish(t, "muse_vis_exact_test");
}
