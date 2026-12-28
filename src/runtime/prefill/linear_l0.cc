#include "runtime/prefill/linear_l0.h"

#include <stdexcept>
#include <string>

#include "kernels/prefill/pf_kernels.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/profile.h"

namespace runtime::prefill {
namespace {
constexpr uint32_t kNs = kernels::kPfSlabWidth;
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::prefill::linear_l0: " + what);
}

// Shared checks do not allocate scratch or open a module: a fused call needs neither slab nor dequant.
void check_linear(const PrefillScratch& s, const loader::DeviceWeight& w, uint32_t M) {
  const model::GemvShape& sh = w.shape;
  require(w.kind == model::WeightKind::Int4, "the prefill walk's linears are all int4; this one is not");
  require(sh.N % kNs == 0, "N = " + std::to_string(sh.N) + " is not a whole number of 1024-column slabs");
  require(sh.K % 64 == 0, "K = " + std::to_string(sh.K) + " is not a multiple of the group size 64");
  require(sh.layout == 0 || sh.layout == 1, "layout " + std::to_string(sh.layout) + " is neither 0 nor 1");
  require(sh.layout != 0 || w.scales != nullptr, "layout 0 weight has no independent scales allocation");
  require(M > 0 && pad256(M) <= s.chunk_cap(),
          "M = " + std::to_string(M) + " padded to 256 exceeds the " + std::to_string(s.chunk_cap()) +
              "-row scratch (the chunk cap)");
}

l0::Kernel& dequant_kernel(KernelCache& kc, PrefillScratch& s, const loader::DeviceWeight& w, bool wide) {
  const model::GemvShape& sh = w.shape;
  require(s.slab_buffer().size() >= size_t(sh.K) * kNs * 2,
          "the slab buffer is smaller than [K][1024] bf16");
  return kc(kernels::pf_dequant_slab_variant(sh.K, sh.N, sh.layout, wide), "pf_dequant_slab");
}

// a chunk wider than 2048 rows walks with the block-store conversion and the
// N-fastest GEMM order - both bit-identical to the plain pair, which a 2048-row chunk keeps (past
// one wave of work-groups a slab, the plain order reads each row block of x once a wave instead
// of once a slab).
bool wide_chunk(uint32_t M) { return pad256(M) > PrefillScratchDims::kCDefault; }
}  // namespace

void linear_l0(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::DeviceWeight& w,
               const uint16_t* x, uint32_t M, float* out, bool bf16_out) {
  const model::GemvShape& sh = w.shape;
  check_linear(s, w, M);
  require(out != nullptr || s.partials.size() >= size_t(pad256(M)) * sh.N * 4,
          "`partials` is smaller than the [pad256(M)][N] fp32 this linear writes");

  const void* scales = sh.layout == 0 ? w.scales->ptr() : nullptr;
  if (out == nullptr) out = s.partials.as<float>();
  require(!bf16_out || M > kPfSmallMaxRows, "a bf16 output needs a chunk of more than " +
                                                std::to_string(kPfSmallMaxRows) + " rows (pf_gemm)");
  // Slab n0's C: column n0 of the fp32 or the bf16 rows.
  const auto at_col = [&](uint32_t n0) {
    return bf16_out ? reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(out) + n0) : out + n0;
  };
  // A short chunk reads the int4 words directly - one launch, no slab, the same bits.
  if (const PfSmallTile* t = pf_q4_tile(M, /*silu=*/false)) {
    gemm_q4(cx, kc, *t, sh.layout, false, M, sh.K, sh.N, x, sh.K, w.mem.ptr(), scales, out, sh.N);
    profile_wait(cx, Phase::kSlabGemm);
    return;
  }
  const bool wide = wide_chunk(M);
  const l0::Mem* res = s.resident_slabs(w.mem.ptr());   // the slabs held for the session: no dequant
  l0::Kernel* dq = res ? nullptr : &dequant_kernel(kc, s, w, wide);
  for (uint32_t n0 = 0; n0 < sh.N; n0 += kNs) {
    const uint16_t* slab = res ? res->as<uint16_t>() + size_t(n0) * sh.K : s.slab_buffer().as<uint16_t>();
    if (dq) {
      cx.launch(*dq, kNs / 16, sh.K / 64, 1, {PtrArg(w.mem.ptr()), PtrArg(scales), PtrArg(slab), arg_val(n0)});
      profile_wait(cx, Phase::kSlabDequant);   // only when B70_PREFILL_PROFILE=1
    }
    // B = the slab [K][1024] (ldb 1024); C = partials from column n0 (ldc N). gemm_l0 pads M.
    const GemmBatch b{M, sh.K, kNs, 1, sh.K, kNs, sh.N, 0, 0, 0};
    gemm_l0(cx, kc, b, x, slab, at_col(n0), /*transB=*/false, wide, bf16_out);
    profile_wait(cx, Phase::kSlabGemm);      // the GEMM's own row, beside the dequant's
  }
}

void linear_l0_silu(Context& cx, KernelCache& kc, PrefillScratch& s,
                    const loader::DeviceWeight& w, const uint16_t* x, uint32_t M, uint16_t* out,
                    uint32_t ldx) {
  const model::GemvShape& sh = w.shape;
  check_linear(s, w, M);
  // The interleave is `gflat = (k/16).32 + k%16`: the linear's N columns are
  // N/2 gate||up PAIRS, so the x row this writes is exactly N/2 wide and the
  // pitch must be it. An `ldx` that is not N/2 would mean a caller whose x is
  // not this linear's output, which is a different kernel's contract.
  require(size_t(ldx) * 2 == size_t(sh.N),
          "ldx = " + std::to_string(ldx) + " is not N/2 for N = " + std::to_string(sh.N));
  // Every slab base is a multiple of 1024 and hence of 32, which is what makes
  // the kernel's "atom b is gate iff b is even" true of the global column too.
  static_assert(kNs % 32 == 0, "the slab width must keep the gate||up 32-column phase");

  const void* scales = sh.layout == 0 ? w.scales->ptr() : nullptr;
  if (const PfSmallTile* t = pf_q4_tile(M, /*silu=*/true)) {   // as linear_l0
    gemm_q4(cx, kc, *t, sh.layout, true, M, sh.K, sh.N, x, sh.K, w.mem.ptr(), scales, out, ldx);
    profile_wait(cx, Phase::kSlabGemm);
    return;
  }
  const bool wide = wide_chunk(M);
  l0::Kernel& dq = dequant_kernel(kc, s, w, wide);
  l0::Mem& slab = s.slab_buffer();
  for (uint32_t n0 = 0; n0 < sh.N; n0 += kNs) {
    cx.launch(dq, kNs / 16, sh.K / 64, 1,
              {PtrArg(w.mem.ptr()), PtrArg(scales), PtrArg(slab.ptr()), arg_val(n0)});
    profile_wait(cx, Phase::kSlabDequant);
    // No fp32 C: the slab's 1024 interleaved columns become x columns
    // [n0/2, n0/2 + 512) of every row. `b.ldc` is unused and left at 0.
    const GemmBatch b{M, sh.K, kNs, 1, sh.K, kNs, 0, 0, 0, 0};
    gemm_l0_silu(cx, kc, b, x, slab.as<uint16_t>(), out + n0 / 2, ldx, wide);
    profile_wait(cx, Phase::kSlabGemm);
  }
}

void make_resident_l0(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::DeviceWeight& w) {
  const model::GemvShape& sh = w.shape;
  require(sh.N % kNs == 0 && (sh.layout == 0 || sh.layout == 1), "a resident weight is the walk's int4 linear");
  l0::Mem& m = s.make_resident_slabs(w.mem.ptr(), size_t(sh.K) * sh.N * 2);
  l0::Kernel& dq = dequant_kernel(kc, s, w, false);
  for (uint32_t n0 = 0; n0 < sh.N; n0 += kNs)
    cx.launch(dq, kNs / 16, sh.K / 64, 1,
              {PtrArg(w.mem.ptr()), PtrArg(sh.layout == 0 ? w.scales->ptr() : nullptr),
               PtrArg(m.as<uint16_t>() + size_t(n0) * sh.K), arg_val(n0)});
}

}  // namespace runtime::prefill
