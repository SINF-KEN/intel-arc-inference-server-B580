#pragma once
#include <cstddef>
#include <cstdint>

#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/buffers.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace runtime::prefill {

// One int4 linear on the L0 backend, probe P-B's slab walk in production: for
// n0 = 0, 1024, ... < N, pf_dequant_slab writes columns [n0, n0 + 1024) into the slab buffer
// and pf_gemm multiplies x [M][K] by it into partials[:, n0 .. n0 + 1024), both on cx's
// in-order list with NO host wait -- between the two, between slabs, or before the consumer.
// M is padded to 256 by gemm_l0; rows [M, pad256(M)) of x are read and of partials written,
// and both buffers have chunk_cap() rows (a multiple of 256), so every padded row exists.
// A chunk of at most kPfQ4MaxRows rows skips the slab - pf_gemm_q4 reads the int4
// words over the whole N in one launch (gemm_l0.h's pf_q4_tile), bit-identical to the walk.
// `out`: the fp32 [pad256(M)][N] it writes in place of `partials` - tensor parallel's row-parallel
// linears write each sub-chunk's half into its own buffer, which must outlive the next linear. Null is partials.
// `bf16_out`: `partials` gets bf16 [pad256(M)][N] instead (gemm_l0's bf16 C) - M above kPfSmallMaxRows only.
void linear_l0(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::DeviceWeight& w,
               const uint16_t* x, uint32_t M, float* out = nullptr, bool bf16_out = false);

// The SAME walk for gate||up, with `pf_silu_mul` fused
// into each slab GEMM's epilogue. `out` is the bf16 x it writes -- [pad256(M)]
// [N/2] at row pitch `ldx` -- and `partials` is not touched at all, which is the
// whole saving: the fp32 [M][34816] rectangle is neither written nor read back.
//
// **`out` must not alias `x`.** The unfused pair could overlap them because the
// GEMM had fully retired before `pf_silu_mul` ran; one kernel that reads row m
// of `x` at pitch K and writes row m of `out` at pitch N/2 cannot. `step.cc`
// gives the MLP's normed activations their own buffer for exactly this reason.
void linear_l0_silu(Context& cx, KernelCache& kc, PrefillScratch& s,
                    const loader::DeviceWeight& w, const uint16_t* x, uint32_t M, uint16_t* out,
                    uint32_t ldx);

// Every slab of `w` dequantised once into s.make_resident_slabs' memory (the walk's own dequant, slab n0 at element
// n0 x K): linear_l0 reads them instead of dequantising each chunk - the same bf16 values, the same GEMM.
void make_resident_l0(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::DeviceWeight& w);

}  // namespace runtime::prefill
