#pragma once
#include <cstdint>
#include <span>
#include <string>

#include "kernels/kernels.h"
#include "loader/loader.h"
#include "runtime/buffers.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill_backend.h"

namespace runtime::prefill {

// The WY-representation chunked gated delta rule for ONE GDN layer over `C` new
// positions, intra-chunk 64. Reads and writes the SAME `gdn_state` and
// `conv_ring` buffers `gdn_step` uses, in place and in decode's layouts, so
// decode continues from position `pos + C` with no translation.
//
//   qkvz_partials  fp32 [C][16384]   the layer's qkv‖z GEMV output at **S = 1**.
//                                    Rounded to bf16 INSIDE, at the single point
//                                    gdn_step.cl:253 rounds -
//                                    which is what self-consistency
//                                    bar rests on.
//   ab_out         fp32 [C][128]     decode's ab_out layout: a at [0,48),
//                                    b at [48,96), zero-padded to 128. The bf16
//                                    round happens inside, at gdn_step.cl:289-290.
//   gdn_state      fp32 [48][128][128]  THIS layer's slice, k-major
//   conv_ring      bf16 [16][10240]     THIS layer's slice, slot-major
//   small          the layer's GDN block base: conv weights at 0, negA at
//                  NEGA_OFF, dt_bias at DTBIAS_OFF, the gated norm at
//                  loader::kGdnOffGatedNorm
//   y              bf16 [C][6144]    the out_proj input.
//                                    `gdn_chunk` owns the WHOLE GDN mixer, so
//                                    its tenth and last launch is
//                                    `pf_gated_head` and `y` is post-gate.
//
// `layer` is not a parameter: the caller passes that layer's pointers, which is
// how `capture.cc:492-493` binds them.
//
// **Two parameters interfaces.md's declaration does not have, both mechanical
// and both recorded rather than silent:**
//   * `PrefillScratch& s` - the nine kernels' scratch. The same deviation
//     is taken for `gdn_chunk` and `attn_chunk`. The tensor contract above is unchanged.
//   * `KernelCache& kc` - binary loading was put on `Context` as
//     `Context::kernel(variant, entry, wg)`; the cache lives beside `Context`
//     instead (`kernels.h`).
//
// At most ten launches per call (gdn_chunk_launches), in the order `gdn.cc` lists them. `C` must be in
// (0, s.chunk_cap()]; anything else throws.
//
// `one_card`: Qwen3.8's one-card walk and a pipeline stage (its rings are one card's, bitwise) bind the one-launch
// intra-chunk kernel on both backends; so does the tp card, by its heads.
// `xq` (the int8 pass, gdn_head_had): the head writes its rows rotated and quantised - out_proj's int8 activations,
// the words and scales pf_quant_had makes of y - at xq / xs (the call's first row; `had_sgn` the rotation's signs over
// the v heads x 128), not y.
void gdn_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t pos, uint32_t C,
               const void* qkvz_partials, const float* ab_out, float* gdn_state,
               uint16_t* conv_ring, const void* small, uint16_t* y, bool partials_bf16 = false,
               bool one_card = false, const float* had_sgn = nullptr, void* xq = nullptr, float* xs = nullptr);
// gdn_chunk over consecutive rows of one layer, call after call with one scratch, state and ring (each call its own rows
// of qkv||z, a||b and y or xq / xs): the same launches and bits. Where a call is six launches (gdn_chunk_launches), those
// that do not depend on each other run side by side.
struct GdnCall {
  uint32_t pos = 0, C = 0;
  const void* qkvz = nullptr;
  const float* ab = nullptr;
  uint16_t* y = nullptr;
  void* xq = nullptr;
  float* xs = nullptr;
};
void gdn_calls(Context& cx, KernelCache& kc, PrefillScratch& s, std::span<const GdnCall> calls, float* gdn_state,
               uint16_t* conv_ring, const void* small, bool partials_bf16, bool one_card, const float* had_sgn);
// the GDN head's sub-group form (Qwen3.8's 16 / 48 heads, its tp card's 8 / 24), which can end in out_proj's int8
// rotation and quantisation (pf_gated_head_had)
bool gdn_head_had(const model::ModelDesc& d);
// The intra-chunk launch's binary (pf_gdn_intra) at these heads, in the kernel folder `dir`: with `own` the int8 pass's own,
// pf_gdn_intra.._I8, where the build holds one.
std::string gdn_intra_variant(const std::string& dir, uint32_t k_heads, uint32_t v_heads, bool own);
// The same for a card's descriptor (ModelDesc or Qwen4ExpDesc): its own in the int8 pass (`i8`: the head writes out_proj's
// int8 rows) of a model that takes it (gdn_intra_i8). The names' lists hold the plain one: the bf16 pass, Qwen3.8's short
// chunks in the int8 pass and every build without the other launch it.
template <class Desc>
std::string gdn_intra_variant(const Desc& card, bool i8, const std::string& dir = kernels::kernel_dir()) {
  return gdn_intra_variant(dir, card.gdn_k_heads, card.gdn_v_heads, i8 && card.gdn_intra_i8);
}

// What one `gdn_chunk` call appends to the L0 list. Asserted through
// `Context::launches()` rather than restated in prose; launch
// arithmetic reads it.
inline constexpr size_t kGdnChunkLaunches = 10;

// Qwen3.8's gdn_chunk runs the conv + l2norm as one launch (pf_gdn_front, bitwise; nine launches), and on one card
// and a tp card A / T / w, u / A2 as one launch as well (pf_gdn_intra, judged; six).
// The launches one gdn_chunk call appends for `d`.
size_t gdn_chunk_launches(const model::ModelDesc& d, bool one_card);
// The prompt pass's GDN rows (step.cc mixer_body) go to gdn_chunk in calls of at most this many rows, each call its
// rows' qkv||z, a||b and y at its position, the scratch reused (bitwise in any call size). The six or nine launches
// against one call at C 2048 / 4096 (gdn_chunk_test --slices): Qwen3.8's one card 256 rows, x0.933 / 0.958; its tp
// card 1024, x0.990 / 0.975. Any other walk: one call (s.chunk_cap() rows).
uint32_t gdn_call_rows(const model::ModelDesc& d, bool one_card);
// the launches of a run's C rows in gdn_call_rows calls
size_t gdn_rows_launches(const model::ModelDesc& d, bool one_card, uint32_t C);

// Qwen3.8 on one card and on a tp card (runtime::prefill_ab_on_gemm): the a||b runs as the dense GEMM (tiled_gemm on its
// B slab, made once by make_route_slabs - still one launch) into ab_out at pitch pf_route_slab_pitch(N), which
// gdn_chunk's pf_gdn_gate reads (judged, not bitwise the GEMV), on both backends.
bool ab_on_gemm(const model::ModelDesc& d);
// the a||b B slabs of the GDN layers in [first, last) (tiled_slab), made on cx's list before the first chunk, so no
// chunk makes one. `m` is the walk's model (a stage's on two cards). Nothing where ab_on_gemm is false.
void make_route_slabs(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::LoadedModel& m, uint32_t first,
                      uint32_t last);

// Qwen3.8's (one card, a tp card) qkv||z partials at a chunk of
// more than kPfSmallMaxRows rows (pf_gemm, pf_gemm_i8): stored as the bf16
// words pf_gdn_front and pf_gated_head round them to (linear_l0's `bf16_out`, gdn_chunk's `partials_bf16`) -
// bitwise, half the bytes. Shorter chunks keep fp32 (pf_gemm_q4 / pf_gemm_small have no bf16 C).
bool qkvz_bf16(const model::ModelDesc& d, uint32_t C);

// --- the scan's DISPATCH PROOF ----------------------------------------------
// A gate run names the scan entry it launched, so its result is tied to that entry.
//
//   * `gdn_scan_entry_name()` is the entry `gdn_chunk` binds.
//   * `gdn_scan_launched_entry()` is the entry string the LAST scan launch was
//     actually built with - `nullptr` until one has happened. A test that
//     prints it after its prefill is reporting the kernel that ran, not the
//     kernel it asked for.
//
// Neither is a configuration API: the selector stays private to `gdn.cc`.
const char* gdn_scan_entry_name();
const char* gdn_scan_launched_entry();

}  // namespace runtime::prefill
