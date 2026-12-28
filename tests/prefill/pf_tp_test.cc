// The tensor-parallel prompt pass's two between-card kernels (src/kernels/prefill/pf_tp.cl) against the CPU, every byte:
// pf_tp_res_fold (the two cards' bf16 halves summed into the residual, with its group sums: prep_ref::res_fold over the
// halves' two slices) and pf_tp_pack_bf16 (a card's fp32 half rounded to the bf16 words that cross), at 1, 7, 1024 and
// 4096 rows. The rows hold zeros of both signs, subnormals, exact ties and random words; a guard row behind each output
// must keep its bytes.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "l0/error.h"
#include "pf_harness.h"
#include "prep_ref.h"

namespace {
using pf_harness::Dev;
using pf_harness::download;
using pf_harness::upload;

constexpr uint32_t kK = 5120, kG = 20;
constexpr uint16_t kGuard = 0x5A5A;

// bf16 rows: every eighth word a zero of either sign or a subnormal, the rest random with a wide range of exponents
std::vector<uint16_t> words(uint32_t M, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint16_t> v(size_t(M) * kK);
  for (size_t i = 0; i < v.size(); ++i) {
    const uint32_t r = rng();
    const uint16_t sign = uint16_t((r >> 16) & 0x8000u);
    if (i % 8 == 0)
      v[i] = sign | ((r & 3u) ? 0u : uint16_t(1 + ((r >> 2) & 0x7Eu)));
    else
      v[i] = sign | uint16_t(((97 + (r >> 8) % 45) << 7) | (r & 0x7Fu));   // 2^-30 .. 2^14
  }
  return v;
}

l0::Kernel kernel(l0::Module& mod, const char* entry) {
  l0::Kernel k = mod.kernel(entry);
  ze_kernel_properties_t p{};
  p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
  ZE_CHECK(zeKernelGetProperties(k.handle(), &p));
  k.group_size(p.requiredGroupSizeX);
  return k;
}

template <class T>
void guarded(std::vector<T>& v, size_t n, T guard) {
  v.resize(n + kK, guard);
}

void fold(Dev& d, l0::Module& mod, uint32_t M) {
  const size_t n = size_t(M) * kK;
  const std::vector<uint16_t> p0 = words(M, 1 + M), p1 = words(M, 2 + M);
  std::vector<uint16_t> resid = words(M, 3 + M);
  std::vector<float> parts(2 * n), sums(size_t(kG) * M);
  for (size_t i = 0; i < n; ++i) parts[i] = prep_ref::f32(p0[i]), parts[n + i] = prep_ref::f32(p1[i]);

  l0::Mem a = upload(d.ctx, d.imm, p0), b = upload(d.ctx, d.imm, p1);
  guarded(resid, n, kGuard);
  l0::Mem r = upload(d.ctx, d.imm, resid);
  std::vector<float> s0;
  guarded(s0, sums.size(), 1.5f);
  l0::Mem s = upload(d.ctx, d.imm, s0);
  l0::Kernel k = kernel(mod, "pf_tp_res_fold");
  k.arg_ptr(0, a.ptr());
  k.arg_ptr(1, b.ptr());
  k.arg_ptr(2, r.ptr());
  k.arg_ptr(3, s.ptr());
  k.arg<uint32_t>(4, M);
  d.run(k, kG, M);

  prep_ref::res_fold(parts.data(), resid.data(), sums.data(), M, kK, 2, kG);
  guarded(sums, sums.size(), 1.5f);
  std::vector<uint16_t> got(resid.size());
  std::vector<float> gs(sums.size());
  download(d.imm, got, r);
  download(d.imm, gs, s);
  CHECK(got == resid);
  CHECK(gs == sums);
  std::printf("pf_tp_res_fold M=%u: the residual and the group sums bit-exact\n", M);
}

void pack(Dev& d, l0::Module& mod, uint32_t M) {
  const size_t n = size_t(M) * kK;
  std::mt19937 rng(9 + M);
  const std::vector<uint16_t> w = words(M, 4 + M);
  std::vector<float> own(n);
  std::vector<uint16_t> want(n);
  for (size_t i = 0; i < n; ++i) {
    // the word's low half: an exact tie every fourth value, else random
    const uint32_t bits = uint32_t(w[i]) << 16 | (i % 4 == 1 ? 0x8000u : rng() & 0xFFFFu);
    own[i] = std::bit_cast<float>(bits);
    want[i] = prep_ref::rne(own[i]);
  }
  l0::Mem in = upload(d.ctx, d.imm, own);
  guarded(want, n, kGuard);
  l0::Mem out = upload(d.ctx, d.imm, std::vector<uint16_t>(n + kK, kGuard));
  l0::Kernel k = kernel(mod, "pf_tp_pack_bf16");
  k.arg_ptr(0, in.ptr());
  k.arg_ptr(1, out.ptr());
  d.run(k, kK / 256, M);
  std::vector<uint16_t> got(want.size());
  download(d.imm, got, out);
  CHECK(got == want);
  std::printf("pf_tp_pack_bf16 M=%u: %zu words bit-exact\n", M, n);
}
}  // namespace

int main() {
  Dev d;
  l0::Module mod(d.ctx, kernels::path(kernels::pf_tp_res_fold_variant(kK, kG)));
  for (uint32_t M : {1u, 7u, 1024u, 4096u}) {
    fold(d, mod, M);
    pack(d, mod, M);
  }
  std::puts("pf_tp_test OK");
  return 0;
}
