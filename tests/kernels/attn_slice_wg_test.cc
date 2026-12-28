// A tensor-parallel card's 8-row DPAS verify attention at 8 key blocks, its key slices over two work-groups
// (attn_verify_dpas.cl SLICE_WG 2, the _SW2 binaries the lists bind, then their attn_verify_slice_merge) against the
// one-work-group build (attn_verify_dpas_M8_T8_Q12KV2[_KV8][_PG2048]): every partial word (mx, sm, acc[256]) of the
// list and every word of v2's reduce over them, bf16 and int8 KV, unpaged and paged (an identity page table). Depths
// through the block-stride changes and past 32k keys, all rows and one inactive.
//   attn_slice_wg_test [--negative] [--bench]
//     --negative: V is zeroed between the two runs - the comparison must fail;
//     --bench: us a layer of the walk alone against the split walk + its merge, at 4,096 and 32,768 keys (8 rows).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <level_zero/ze_api.h>

#include "check.h"
#include "kernels/kernels.h"
#include "prefill/pf_harness.h"
#include "runtime/control.h"

namespace {
constexpr uint32_t kM = 8, kT = 8, kQ = 12, kKv = 2, kHD = 256, kPart = 258, kRow = kQ * kHD;
constexpr uint32_t kPage = 2048, kCapacity = 20 * kPage;   // past 32,768 + 8 keys, whole pages
constexpr size_t kListWords = size_t(kQ) * kT * kM * kPart;   // the list's partials (the split walk's slices after)
struct Inputs {
  l0::Mem k8, v8, ks, vs, k16, v16, q, gate, pages, control;
  Inputs(pf_harness::Dev& d)
      : k8(d.ctx, l0::MemKind::Device, size_t(kCapacity) * kKv * kHD),
        v8(d.ctx, l0::MemKind::Device, k8.size()),
        ks(d.ctx, l0::MemKind::Device, size_t(kCapacity) * kKv * 2),
        vs(d.ctx, l0::MemKind::Device, ks.size()),
        k16(d.ctx, l0::MemKind::Device, size_t(kCapacity) * kKv * kHD * 2),
        v16(d.ctx, l0::MemKind::Device, k16.size()),
        q(d.ctx, l0::MemKind::Device, size_t(kM) * kRow * 4),
        gate(d.ctx, l0::MemKind::Device, q.size()),
        pages(d.ctx, l0::MemKind::Device, size_t(kCapacity / kPage) * 4),
        control(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control)) {
    std::vector<int8_t> data(k8.size());
    for (size_t i = 0; i < data.size(); ++i) data[i] = int8_t((i * 37 + i / 512) % 255 - 127);
    d.imm.copy(k8.ptr(), data.data(), data.size());
    // bf16 rows: sign and mantissa from a pattern, exponents 2^-3 .. 2^4 (finite, varied).
    std::vector<uint16_t> h(k16.size() / 2);
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = uint16_t(((i * 2654435761u) >> 7 & 0x807Fu) | (0x3E00u + ((i * 40503u) >> 5) % 8 * 0x80u));
    d.imm.copy(k16.ptr(), h.data(), k16.size());
    fill_v(d);
    std::vector<uint16_t> scales(ks.size() / 2);
    const uint16_t special[] = {0, 0x8000, 1, 0x3FF, 0x400, 0x7BFF, 0x2000, 0x2400};
    for (size_t i = 0; i < scales.size(); ++i)
      scales[i] = i % 257 == 0 ? special[(i / 257) % 8] : uint16_t(0x2000 + i % 512);
    d.imm.copy(ks.ptr(), scales.data(), ks.size());
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = uint16_t(0x2000 + (i * 7919u) % 1024);
    d.imm.copy(vs.ptr(), scales.data(), vs.size());
    std::vector<uint32_t> table(kCapacity / kPage);
    for (uint32_t i = 0; i < table.size(); ++i) table[i] = i;
    d.imm.copy(pages.ptr(), table.data(), pages.size());
    auto queries = pf_harness::random_f32(size_t(kM) * kRow, 301, 0.0f, 0.03f);
    auto gates = pf_harness::random_f32(size_t(kM) * kRow, 302, 0.0f, 1.0f);
    d.imm.copy(q.ptr(), queries.data(), q.size());
    d.imm.copy(gate.ptr(), gates.data(), gate.size());
  }
  void fill_v(pf_harness::Dev& d) {
    std::vector<int8_t> data(v8.size());
    for (size_t i = 0; i < data.size(); ++i) data[i] = int8_t((i * 13 + i / 256) % 255 - 127);
    d.imm.copy(v8.ptr(), data.data(), data.size());
    std::vector<uint16_t> h(v16.size() / 2);
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = uint16_t(((i * 2246822519u) >> 9 & 0x807Fu) | (0x3E00u + ((i * 31337u) >> 4) % 8 * 0x80u));
    d.imm.copy(v16.ptr(), h.data(), v16.size());
  }
  void set(uint32_t pos, uint32_t active) {
    auto* c = control.as<runtime::Control>();
    *c = runtime::Control{};
    c->pos = pos;
    c->n_active = active;
  }
};
// The walk (and, split, its merge) then the reduce, `reps` times in one list.
struct Step {
  bool split;
  l0::Module module, red_module;
  l0::Kernel dec, reduce;
  l0::Mem partial, out;
  std::vector<l0::Kernel> merge;   // the split binary's attn_verify_slice_merge (none for the reference)
  l0::CmdList list;
  Step(pf_harness::Dev& d, Inputs& in, bool split, bool kv8, bool paged, uint32_t reps = 1, bool with_reduce = true)
      : split(split),
        module(d.ctx, kernels::path(name(split, kv8, paged))),
        red_module(d.ctx, kernels::path(pg(kv8 ? kernels::attn_v2_kv8_variant(kM, kT, kQ, kKv)
                                               : kernels::attn_v2_variant(kM, kT, kQ, kKv), paged))),
        dec(module.kernel(kv8 ? "attn_verify_dpas_kv8" : "attn_verify_dpas")),
        reduce(red_module.kernel(kv8 ? "attn_reduce_v2_kv8" : "attn_reduce_v2")),
        partial(d.ctx, l0::MemKind::Device, (3 * kListWords + 16) * 4),
        out(d.ctx, l0::MemKind::Device, (size_t(kM) * kRow + 16) * 2), list(l0::CmdList::regular(d.ctx)) {
    ze_kernel_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    CHECK(zeKernelGetProperties(dec.handle(), &p) == ZE_RESULT_SUCCESS && p.requiredGroupSizeX >= 16);
    dec.group_size(p.requiredGroupSizeX);
    reduce.group_size(256);
    uint32_t a = 0;
    dec.arg_ptr(a++, in.control.ptr()); dec.arg_ptr(a++, in.q.ptr());
    if (kv8) {
      dec.arg_ptr(a++, in.k8.ptr()); dec.arg_ptr(a++, in.ks.ptr());
      dec.arg_ptr(a++, in.v8.ptr()); dec.arg_ptr(a++, in.vs.ptr());
    } else {
      dec.arg_ptr(a++, in.k16.ptr()); dec.arg_ptr(a++, in.v16.ptr());
    }
    dec.arg_ptr(a++, partial.ptr());
    if (paged) dec.arg_ptr(a, in.pages.ptr());
    reduce.arg_ptr(0, in.control.ptr()); reduce.arg_ptr(1, partial.ptr());
    reduce.arg_ptr(2, in.gate.ptr()); reduce.arg_ptr(3, out.ptr());
    if (split) {
      merge.push_back(module.kernel("attn_verify_slice_merge"));
      merge[0].group_size(kHD);
      merge[0].arg_ptr(0, in.control.ptr());
      merge[0].arg_ptr(1, partial.ptr());
    }
    for (uint32_t r = 0; r < reps; ++r) {
      list.launch(dec, kKv, kT, split ? kernels::attn_verify_slice_wgs(kM, kT, kQ, kKv) : 1);
      if (split) list.launch(merge[0], kQ, kT);
      if (with_reduce) list.launch(reduce, kQ, kM);
    }
    list.close();
  }
  static std::string pg(const std::string& n, bool paged) { return paged ? kernels::kv_paged(n) : n; }
  // the lists' name (kernels::attn_verify_dpas_variant carries _SW2 at this shape) or the one-work-group reference's
  static std::string name(bool split, bool kv8, bool paged) {
    const std::string n = split ? kernels::attn_verify_dpas_variant(kM, kT, kv8, kQ, kKv)
                                : "attn_verify_dpas_M8_T8_Q12KV2" + std::string(kv8 ? "_KV8" : "");
    return pg(n, paged);
  }
  void clear(pf_harness::Dev& d) {
    d.imm.fill(partial.ptr(), 0x7FAFF00Du, partial.size());
    d.imm.fill(out.ptr(), 0xA55AA55Au, out.size());
  }
  void run(pf_harness::Dev& d) { d.q.execute(list, &d.fence); d.fence.wait(); }
};
// Mismatched words over the list's partials and the outputs (the guard words past the outputs' end must be
// untouched); `finite` counts the output words that are finite bf16, so a case that only compares NaN to NaN is visible.
size_t compare(pf_harness::Dev& d, Step& a, Step& b, size_t* finite) {
  size_t bad = 0;
  std::vector<uint32_t> lhs(kListWords), rhs(kListWords);
  d.imm.copy(lhs.data(), a.partial.ptr(), kListWords * 4);
  d.imm.copy(rhs.data(), b.partial.ptr(), kListWords * 4);
  for (size_t i = 0; i < lhs.size(); ++i) bad += lhs[i] != rhs[i];
  lhs.resize(a.out.size() / 4);
  rhs.resize(lhs.size());
  d.imm.copy(lhs.data(), a.out.ptr(), a.out.size());
  d.imm.copy(rhs.data(), b.out.ptr(), b.out.size());
  for (size_t i = 0; i < lhs.size(); ++i) bad += lhs[i] != rhs[i];
  for (size_t i = lhs.size() - 8; i < lhs.size(); ++i) {
    CHECK_EQ(lhs[i], 0xA55AA55Au); CHECK_EQ(rhs[i], 0xA55AA55Au);
  }
  for (size_t i = 0; i + 8 < lhs.size(); ++i)
    for (uint32_t w : {lhs[i] & 0xFFFFu, lhs[i] >> 16})
      if ((w & 0x7F80u) != 0x7F80u) ++*finite;
  return bad;
}
// The rows of a 5-, 6- or 7-row list of a tp card against the 8-row binary's at the same key blocks with as many rows
// active: every word of the reduce's output, bf16 and int8 KV, 8 key blocks (unpaged and paged) and 32.
size_t short_lists(pf_harness::Dev& d, Inputs& in) {
  size_t cases = 0;
  for (const uint32_t T : {8u, 32u})
    for (const bool kv8 : {false, true})
      for (const bool paged : {false, true}) {
        if (paged && T == 32) continue;   // the 8-row binary at 32 blocks is built unpaged
        const auto rows = [&](uint32_t M, uint32_t active, uint32_t pos) {
          const std::string walk = M == kM && T == kT ? Step::name(false, kv8, paged)
                                                      : Step::pg(kernels::attn_verify_dpas_variant(M, T, kv8, kQ, kKv), paged);
          l0::Module dm(d.ctx, kernels::path(walk)), rm(d.ctx, kernels::path(Step::pg(
              kv8 ? kernels::attn_v2_kv8_variant(M, T, kQ, kKv) : kernels::attn_v2_variant(M, T, kQ, kKv), paged)));
          l0::Kernel dec = dm.kernel(kv8 ? "attn_verify_dpas_kv8" : "attn_verify_dpas"),
                     red = rm.kernel(kv8 ? "attn_reduce_v2_kv8" : "attn_reduce_v2");
          ze_kernel_properties_t p{};
          p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
          CHECK(zeKernelGetProperties(dec.handle(), &p) == ZE_RESULT_SUCCESS && p.requiredGroupSizeX >= 16);
          dec.group_size(p.requiredGroupSizeX);
          red.group_size(256);
          l0::Mem part(d.ctx, l0::MemKind::Device, 2 * size_t(kQ) * T * M * kPart * 4),
              out(d.ctx, l0::MemKind::Device, size_t(M) * kRow * 2);
          d.imm.fill(out.ptr(), 0u, out.size());
          in.set(pos, active);
          uint32_t a = 0;
          for (const void* b : {in.control.ptr(), in.q.ptr()}) dec.arg_ptr(a++, b);
          if (kv8)
            for (const void* b : {in.k8.ptr(), in.ks.ptr(), in.v8.ptr(), in.vs.ptr()}) dec.arg_ptr(a++, b);
          else
            for (const void* b : {in.k16.ptr(), in.v16.ptr()}) dec.arg_ptr(a++, b);
          dec.arg_ptr(a++, part.ptr());
          if (paged) dec.arg_ptr(a, in.pages.ptr());
          red.arg_ptr(0, in.control.ptr()); red.arg_ptr(1, part.ptr());
          red.arg_ptr(2, in.gate.ptr()); red.arg_ptr(3, out.ptr());
          l0::CmdList list = l0::CmdList::regular(d.ctx);
          list.launch(dec, kKv, T, 1);
          list.launch(red, kQ, M);
          list.close();
          d.q.execute(list, &d.fence);
          d.fence.wait();
          std::vector<uint16_t> v(size_t(active) * kRow);
          d.imm.copy(v.data(), out.ptr(), v.size() * 2);
          return v;
        };
        for (const uint32_t M : {5u, 6u, 7u})
          for (const uint32_t pos : {0u, 31u, 127u, 2047u, 4096u, 11585u, 32768u, 40945u}) {
            const std::vector<uint16_t> got = rows(M, M, pos), want = rows(kM, M, pos);
            size_t bad = 0, finite = 0;
            for (size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i], finite += (got[i] & 0x7F80u) != 0x7F80u;
            if (bad) std::printf("%u rows, %u key blocks, %s %s, pos %u: %zu words differ from the 8-row list's\n", M, T,
                                 kv8 ? "int8" : "bf16", paged ? "paged" : "unpaged", pos, bad);
            CHECK(bad == 0 && finite > 0);
            ++cases;
          }
      }
  return cases;
}
double us_a_launch(pf_harness::Dev& d, Step& s, uint32_t reps) {
  s.run(d);   // warm
  const auto t0 = std::chrono::steady_clock::now();
  s.run(d);
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}
}  // namespace

int main(int argc, char** argv) {
  bool negative = false, bench = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--negative") negative = true;
    else if (arg == "--bench") bench = true;
    else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
  }
  CHECK_EQ(kernels::attn_verify_slice_wgs(kM, kT, kQ, kKv), 2u);
  pf_harness::Dev d;
  Inputs input(d);
  if (bench) {
    constexpr uint32_t kReps = 200;
    for (bool kv8 : {false, true})
      for (bool paged : {false, true}) {
        Step one(d, input, false, kv8, paged, kReps, false), two(d, input, true, kv8, paged, kReps, false);
        for (uint32_t keys : {4096u, 32768u}) {
          input.set(keys, kM);   // rows at keys + 1 .. keys + 8: one block size (pos keys - 1 crosses one, 2x the walk)
          const double a = us_a_launch(d, one, kReps), b = us_a_launch(d, two, kReps);
          std::printf("bench %s %s keys=%u: one work-group %.2f us, split + merge %.2f us (x%.3f)\n",
                      kv8 ? "int8" : "bf16", paged ? "paged" : "unpaged", keys, a, b, a / b);
          std::fflush(stdout);
        }
      }
    return 0;
  }
  size_t cases = 0, total_bad = 0;
  for (bool kv8 : {false, true})
    for (bool paged : {false, true}) {
      Step one(d, input, false, kv8, paged), two(d, input, true, kv8, paged);
      for (uint32_t pos : {0u, 1u, 15u, 31u, 32u, 63u, 64u, 127u, 511u, 2047u, 2048u, 2049u, 4093u, 4095u, 4096u,
                           11583u, 11585u, 16383u, 32760u, 32768u, 40952u}) {
        for (uint32_t active : {kM, kM - 1}) {
          input.set(pos, active);
          one.clear(d); two.clear(d);
          one.run(d);
          if (negative) d.imm.fill(kv8 ? input.v8.ptr() : input.v16.ptr(), 0u, kv8 ? input.v8.size() : input.v16.size());
          two.run(d);
          size_t finite = 0;
          const size_t bad = compare(d, one, two, &finite);
          std::printf("bitwise %s %s active=%u pos=%u bad_words=%zu finite_out=%zu\n", kv8 ? "int8" : "bf16",
                      paged ? "paged" : "unpaged", active, pos, bad, finite);
          std::fflush(stdout);
          CHECK(finite > 0);
          total_bad += bad;
          if (!negative) CHECK_EQ(bad, size_t(0));
          ++cases;
          if (negative) input.fill_v(d);
        }
      }
    }
  if (negative) {
    CHECK(total_bad > 0);
    std::printf("attn_slice_wg_test --negative: %zu cases, %zu mismatched words (expected > 0)\n", cases, total_bad);
    return 0;
  }
  std::printf("attn_slice_wg_test: %zu cases PASS, guards intact\n", cases);
  std::printf("attn_slice_wg_test: 5, 6 and 7 rows against the 8-row list's, %zu cases bitwise\n", short_lists(d, input));
  return 0;
}
