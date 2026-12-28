#pragma once
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "common/fq4.h"
#include "loader/muse15_layout.h"
#include "loader/safetensors.h"
#include "model/muse15.h"

// The host half of the Muse Glimmer 1.5 loader: the release's tensors repacked into the device layouts
// loader/muse15_layout.h sizes, with no Level Zero, so tests/loader/muse15_repack_test.cc runs it on any host over a
// synthetic checkpoint in the release's naming.
//
// One weight format: every text linear, the embedding and lm_head packed fractional_q4 g256 -
// `<base>.weight_packed` U8 [N][K/2], `.weight_scale` and `.weight_offset` F16 [N][K/256]; the norms BF16 `.weight`.
// The vision tower's tensors are not read (a text-only load leaves them, and nothing else, unconsumed).
//
// Refusals are by name: check_names holds the checkpoint's text tensors to muse_expected_names both ways.
namespace loader {

// Every text tensor of the release's checkpoint of `d`, by name (muse_ref.expected_bases with the packed suffixes).
std::vector<std::string> muse_expected_names(const model::Muse15Desc& d);
// Whether `name` is the vision tower's or its projector's (not read by a text-only load).
bool muse_is_vision_name(const std::string& name);

// One linear on the card (muse15_layout.h).
struct MuseHostLinear {
  std::vector<uint32_t> codes;   // [K/8][N]
  std::vector<uint16_t> scale;   // f16 [K/256][N]
  std::vector<uint16_t> offset;  // f16 [K/256][N]
  size_t bytes() const {
    return codes.size() * 4 + scale.size() * 2 + offset.size() * 2;
  }
};

// Sizes `out` for a K x N linear (zeroed).
void muse_linear_init(uint32_t K, uint32_t N, MuseHostLinear& out);
// Writes `part`'s rows into `out` (sized by muse_linear_init for N rows) at rows n0..n0 + part.N.
void muse_repack_rows(const common::Fq4Packed& part, uint32_t N, uint32_t n0, MuseHostLinear& out);
// Zero-bounce variant: transposes code rows [r0, r1) (in K/8 u32 rows) into `dst_codes` (pitched by N u32s, starting
// at row r0) and, when `dst_scale` and `dst_offset` are non-null, transposes all K/256 scale/offset groups into them.
void muse_repack_rows_into(const common::Fq4Packed& part, uint32_t N, uint32_t n0, uint32_t r0, uint32_t r1,
                           uint32_t* dst_codes, uint16_t* dst_scale, uint16_t* dst_offset);
// General N- and K-sliced zero-bounce repack for tensor parallel sharding: transposes source rows
// [src_n0, src_n0 + src_n_cnt) and K-word rows [r0, r1) / scale-offset groups [g0, g1) into destination columns
// [dst_n0, dst_n0 + src_n_cnt) of a matrix pitched by `dst_N` columns.
void muse_repack_slice_into(const common::Fq4Packed& part, uint32_t src_n0, uint32_t src_n_cnt, uint32_t dst_N,
                            uint32_t dst_n0, uint32_t r0, uint32_t r1, uint32_t g0, uint32_t g1, uint32_t* dst_codes,
                            uint16_t* dst_scale, uint16_t* dst_offset);

// The sliding layers' RoPE table fp32 [max_len][2][head_dim / 2], cos at [p][0][i], sin at [p][1][i], NOT rounded to
// bf16 (the qat recipe rotates in fp32): inv[i] = 1 / powf(theta, float(2i) / head_dim), ang = float(p) x inv[i].
std::vector<float> muse_rope_table(const model::Muse15Desc& d, uint32_t max_len);

struct MuseHostLayer {
  MuseHostLinear lin[4];      // Muse15Desc::layer_linears() order: QkvG, OProj, GateUp, Down
  std::vector<float> norms;   // fp32 [4][hidden]: bf16(1 + w) of input, post-attention, pre-MLP, post-MLP
};

// The embedding as the release stores it, for the gather (row n: codes + n K/2, scale and offset + n K/256).
struct MuseEmbedSrc {
  const uint8_t* codes = nullptr;
  const uint16_t* scale = nullptr;
  const uint16_t* offset = nullptr;
};

class MuseCheckpoint {
 public:
  // `set` must outlive this object (its mmaps are the repack's source).
  MuseCheckpoint(const model::Muse15Desc& d, const SafetensorsSet& set);

  // Throws naming up to five unexpected text tensors, else the first missing one. Before any repack.
  void check_names() const;
  void repack_layer(uint32_t layer, MuseHostLayer& out);
  void repack_layer_into(uint32_t layer, uint32_t* codes[4], uint16_t* scale[4], uint16_t* offset[4], float* norms);
  // Tensor-parallel layer repack for card `rank` of `world` (1 or 2): splits QkvG/GateUp column-wise per part and
  // OProj/Down row-wise along K/group boundaries; replicates the 4 layer norms.
  void repack_layer_tp_into(uint32_t layer, uint32_t rank, uint32_t world, uint32_t* codes[4], uint16_t* scale[4],
                            uint16_t* offset[4], float* norms);
  MuseEmbedSrc embed();
  std::vector<float> final_norm();   // plain w [hidden]
  void lm_head(MuseHostLinear& out);
  common::Fq4Packed lm_head_packed();
  // Text tensors nothing read, up to five names in `names`.
  size_t unconsumed(std::string* names = nullptr) const;
  const model::Muse15Desc& desc() const { return d_; }

 private:
  struct Packed {
    const uint8_t* codes;
    const uint16_t* scale;
    const uint16_t* offset;
  };
  Packed packed(const std::string& base, uint32_t K, uint32_t N);
  const uint16_t* bf16(const std::string& name, uint64_t elems);
  void linear(const std::string& prefix, const model::MuseLinear& w, MuseHostLinear& out);

  model::Muse15Desc d_;
  const SafetensorsSet& set_;
  std::set<std::string> consumed_;
};

}  // namespace loader
