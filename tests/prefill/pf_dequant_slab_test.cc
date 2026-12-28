// pf_dequant_slab vs pf_dequant_tile, BITWISE, every slab of every production int4 shape at
// the layout the loader ships it in. And the W8A16 export's layout 4 (int8 GPTQ [K/4][N] words, code + 128 in byte
// k % 4, f16 g64 scales) on a Qwen4-35B-A3B tp card's dense linears: pf_dequant_slab (plain and block-store) and the
// zero-padded tail's pf_int4_slab_dequant against the host's single RNE of (q - 128) x scale, BITWISE.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/int4.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "pf_harness.h"

namespace {
constexpr uint32_t kNS = kernels::kPfSlabWidth;

void shape_case(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t layout) {
  const common::Int4Gptq w = common::Int4Gptq::random(K, N, 7 + K + N);
  const std::vector<uint32_t> words = layout == 0 ? w.qweight : w.tiled();
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, words);
  l0::Mem ds = pf_harness::upload(d.ctx, d.imm, w.scales);   // unread by layout 1
  l0::Mem full(d.ctx, l0::MemKind::Device, size_t(K) * N * 2);
  l0::Mem slab(d.ctx, l0::MemKind::Device, size_t(K) * kNS * 2);
  l0::Module mfull(d.ctx, kernels::path(kernels::pf_dequant_variant(K, N, layout)));
  l0::Kernel kfull = mfull.kernel("pf_dequant_tile");
  kfull.group_size(16);
  kfull.arg_ptr(0, dw.ptr());
  kfull.arg_ptr(1, layout == 0 ? ds.ptr() : nullptr);
  kfull.arg_ptr(2, full.ptr());
  d.run(kfull, N / 16, K / 64);
  std::vector<uint16_t> ref(size_t(K) * N);
  pf_harness::download(d.imm, ref, full);

  l0::Module mslab(d.ctx, kernels::path(kernels::pf_dequant_slab_variant(K, N, layout)));
  l0::Kernel kslab = mslab.kernel("pf_dequant_slab");
  kslab.group_size(16);
  kslab.arg_ptr(0, dw.ptr());
  kslab.arg_ptr(1, layout == 0 ? ds.ptr() : nullptr);
  kslab.arg_ptr(2, slab.ptr());
  std::vector<uint16_t> got(size_t(K) * kNS);
  for (uint32_t n0 = 0; n0 < N; n0 += kNS) {
    kslab.arg(3, n0);
    d.run(kslab, kNS / 16, K / 64);
    pf_harness::download(d.imm, got, slab);
    for (uint32_t k = 0; k < K; ++k)
      if (std::memcmp(&got[size_t(k) * kNS], &ref[size_t(k) * N + n0], kNS * 2) != 0) {
        std::fprintf(stderr, "K=%u N=%u L%u slab n0=%u: row k=%u differs\n", K, N, layout, n0, k);
        CHECK(false);
      }
  }
  std::printf("pf_dequant_slab K=%u N=%u L%u: %u slabs bit-exact vs pf_dequant_tile\n", K, N,
              layout, N / kNS);
}

// layout 4: random codes and the int4 form's random f16 scales; ref[k][n] = rne_bf16((q - 128) x scale)
void layout4_case(pf_harness::Dev& d, uint32_t K, uint32_t N) {
  const common::Int4Gptq i4 = common::Int4Gptq::random(K, N, 11 + K + N);   // its scales
  std::mt19937 g(K ^ (N << 8));
  std::vector<uint32_t> words(size_t(K / 4) * N);
  for (uint32_t& v : words) v = uint32_t(g());
  std::vector<uint16_t> ref(size_t(K) * N);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t n = 0; n < N; ++n) {
      const int q = int((words[size_t(k / 4) * N + n] >> (8 * (k % 4))) & 0xFFu) - 128;
      ref[size_t(k) * N + n] = common::f32_to_bf16(float(q) * common::f16_to_f32(i4.scales[size_t(k / 64) * N + n]));
    }
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, words);
  l0::Mem ds = pf_harness::upload(d.ctx, d.imm, i4.scales);
  l0::Mem slab(d.ctx, l0::MemKind::Device, size_t(K) * kNS * 2);
  std::vector<uint16_t> got(size_t(K) * kNS);
  const bool tail = N % kNS != 0;
  for (const bool bs : tail ? std::vector<bool>{false} : std::vector<bool>{false, true}) {
    const std::string v = tail ? "pf_int4_slab_K" + std::to_string(K) + "_N" + std::to_string(N) + "_L4"
                               : kernels::pf_dequant_slab_variant(K, N, 4, bs);
    l0::Module m(d.ctx, kernels::path(v));
    l0::Kernel k8 = m.kernel(tail ? "pf_int4_slab_dequant" : "pf_dequant_slab");
    k8.group_size(16);
    k8.arg_ptr(0, dw.ptr());
    k8.arg_ptr(1, ds.ptr());
    k8.arg_ptr(2, slab.ptr());
    for (uint32_t n0 = 0; n0 < N; n0 += kNS) {
      k8.arg(3, n0);
      if (tail) k8.arg(4, kNS);   // the last slab zero-padded past N
      d.run(k8, kNS / 16, K / 64);
      pf_harness::download(d.imm, got, slab);
      for (uint32_t k = 0; k < K; ++k)
        for (uint32_t c = 0; c < kNS; ++c) {
          const uint16_t want = n0 + c < N ? ref[size_t(k) * N + n0 + c] : uint16_t(0);
          if (got[size_t(k) * kNS + c] != want) {
            std::fprintf(stderr, "%s n0=%u: k=%u column %u is 0x%04x, want 0x%04x\n", v.c_str(), n0, k, n0 + c,
                         got[size_t(k) * kNS + c], want);
            CHECK(false);
          }
        }
    }
    std::printf("%s: %u slabs bit-exact vs the host's (q - 128) x scale\n", v.c_str(), (N + kNS - 1) / kNS);
  }
}
}  // namespace

int main() {
  pf_harness::Dev d;
  shape_case(d, 5120, 16384, 1);
  shape_case(d, 6144, 5120, 0);
  shape_case(d, 5120, 34816, 0);
  shape_case(d, 17408, 5120, 0);
  shape_case(d, 5120, 14336, 0);
#if B70_Q4M_TP
  layout4_case(d, 2048, 6144);   // GDN qkv||z (a tp card's half)
  layout4_case(d, 2048, 4608);   // QSA q||gate||k||v (the tail form)
  layout4_case(d, 2048, 2048);   // GDN out_proj, QSA o_proj
#endif
  std::puts("pf_dequant_slab_test OK");
  return 0;
}
