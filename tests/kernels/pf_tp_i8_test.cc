// pf_tp_i8.cl's two entries on the card against a CPU reference, bit for bit, at every built width and form:
//   pf_tp_pack_i8: a half's rows to int8 words and a scale a row and 64 columns (rotq_ref.h quant_g64's arithmetic) - from
//     bf16 rows also pf_moe_i8_quant's bytes at the widths that kernel is built at;
//   pf_tp_sum_i8: q0 s0 + q1 s1, each product and the sum rounded to fp32 once, then to bf16 where the build writes bf16.
// At 1, 3, 63, 64, 65, 1000 and 4096 rows and once at 16384 (a chunk's most), started at a row past the buffer's first;
// the rows around the launch's keep their bytes. The rows hold normal values, all-zero groups, one large value a group,
// a group of the largest finite bf16 value in both signs, and tiny ones.
// --bench: each entry's time at 4096 rows.
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "l0/cmdlist.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "rotq_ref.h"

namespace {
using common::bf16_to_f32;
using common::f32_to_bf16;
constexpr uint32_t kGuard = 2;   // the rows before and after a launch's
constexpr uint8_t kFill = 0xA5;

struct Form {
  uint32_t K;
  bool in_f32, out_f32;
  const char* same;   // a binary whose pf_moe_i8_quant packs the same bytes, or null
};
constexpr Form kForms[] = {{2048, false, false, "pf_moe_i8gu_K2048_N512"},
                           {2560, false, false, "pf_moe_i8gu_K2560_N640"},
                           {5120, false, true, nullptr},
                           {2304, true, true, nullptr}};

std::vector<float> rows_of(uint32_t rows, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.f, 1.f);
  std::vector<float> v(size_t(rows) * K);
  for (size_t i = 0; i < v.size(); ++i) v[i] = g(rng);
  const float top = bf16_to_f32(0x7F7F);   // the largest finite bf16
  for (size_t q = 0; q * 64 < v.size(); ++q) {
    float* const p = v.data() + q * 64;
    switch ((q + seed) % 7) {
      case 1: std::fill(p, p + 64, 0.f); break;
      case 2: p[q % 64] = 3000.f; break;
      case 3:
        for (int i = 0; i < 64; ++i) p[i] = i % 3 == 0 ? top : i % 3 == 1 ? -top : p[i];
        break;
      case 4:
        for (int i = 0; i < 64; ++i) p[i] *= 0x1p-90f;
        break;
      case 5: p[q % 64] = -0.f; break;
      default: break;
    }
  }
  return v;
}
template <class T>
size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
  CHECK_EQ(a.size(), b.size());
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return n;
}
}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  l0::Context ctx(0);
  auto list = l0::CmdList::immediate(ctx);
  const auto upload = [&](const auto& v) {
    l0::Mem m(ctx, l0::MemKind::Device, v.size() * sizeof(v[0]), 4096);
    list.copy(m.ptr(), v.data(), v.size() * sizeof(v[0]));
    return m;
  };
  const auto read = [&](const l0::Mem& m, auto zero) {
    std::vector<decltype(zero)> v(m.size() / sizeof(zero));
    list.copy(v.data(), m.ptr(), m.size());
    return v;
  };
  const auto filled = [&](size_t bytes) { return upload(std::vector<uint8_t>(bytes, kFill)); };
  const auto run = [&](l0::Kernel& k, uint32_t groups, auto... args) {
    k.group_size(64);
    uint32_t i = 0;
    const auto set = [&](auto a) {
      if constexpr (std::is_pointer_v<decltype(a)>) k.arg_ptr(i++, a);
      else k.arg(i++, a);
    };
    (set(args), ...);
    list.launch(k, groups, 1, 1);
  };
  for (const Form& f : kForms) {
    const std::string name = kernels::pf_tp_i8_variant(f.K, f.in_f32, f.out_f32);
    if (!std::filesystem::exists(kernels::path(name))) {
      std::printf("%s: not built\n", name.c_str());
      continue;
    }
    l0::Module mod(ctx, kernels::path(name));
    auto pack = mod.kernel("pf_tp_pack_i8"), sum = mod.kernel("pf_tp_sum_i8");
    const uint32_t K = f.K, G = K / 64;
    std::unique_ptr<l0::Module> other;
    if (f.same && std::filesystem::exists(kernels::path(f.same))) other = std::make_unique<l0::Module>(ctx, kernels::path(f.same));
    for (const uint32_t rows : {1u, 3u, 63u, 64u, 65u, 1000u, 4096u, 16384u}) {
      if (rows == 16384 && f.K > 2560) continue;   // a chunk's most there is 4096 rows
      const uint32_t all = rows + 2 * kGuard, groups = (rows + kernels::kPfTpI8Rows - 1) / kernels::kPfTpI8Rows;
      std::vector<int8_t> wq[2];
      std::vector<float> ws[2];
      std::vector<l0::Mem> q, s;
      size_t bad = 0;
      for (uint32_t c = 0; c < 2; ++c) {   // card 0's half and card 1's
        std::vector<float> v = rows_of(all, K, 5 * rows + c);
        std::vector<uint16_t> b(v.size());
        for (size_t i = 0; i < v.size(); ++i) b[i] = f32_to_bf16(v[i]);
        if (!f.in_f32)
          for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_to_f32(b[i]);
        wq[c].assign(v.size(), int8_t(kFill));
        ws[c].assign(size_t(all) * G, std::bit_cast<float>(0xA5A5A5A5u));
        for (uint32_t r = kGuard; r < kGuard + rows; ++r)
          rotq_ref::quant_g64({v.begin() + size_t(r) * K, v.begin() + size_t(r + 1) * K}, wq[c].data() + size_t(r) * K,
                              ws[c].data() + size_t(r) * G);
        const l0::Mem x = f.in_f32 ? upload(v) : upload(b);
        const uint8_t* const xp = x.as<uint8_t>() + size_t(kGuard) * K * (f.in_f32 ? 4 : 2);
        q.push_back(filled(size_t(all) * K));
        s.push_back(filled(size_t(all) * G * 4));
        run(pack, groups, xp, q[c].as<uint8_t>() + size_t(kGuard) * K, s[c].as<float>() + size_t(kGuard) * G, rows);
        const auto gq = read(q[c], int8_t{});
        const auto gs = read(s[c], 0.f);
        bad += differ(gq, wq[c]) + differ(gs, ws[c]);
        if (other) {
          const l0::Mem oq = filled(size_t(all) * K), os = filled(size_t(all) * G * 4);
          auto k = other->kernel("pf_moe_i8_quant");
          run(k, groups, xp, oq.as<uint8_t>() + size_t(kGuard) * K, os.as<float>() + size_t(kGuard) * G, rows);
          CHECK_EQ(differ(read(oq, int8_t{}), gq) + differ(read(os, 0.f), gs), 0u);
        }
      }
      const size_t ob = f.out_f32 ? 4 : 2, at = size_t(kGuard) * K, g0 = size_t(kGuard) * G;
      const l0::Mem out = filled(size_t(all) * K * ob);
      run(sum, groups, q[0].as<uint8_t>() + at, s[0].as<float>() + g0, q[1].as<uint8_t>() + at, s[1].as<float>() + g0,
          out.as<uint8_t>() + at * ob, rows);
      std::vector<uint8_t> want(size_t(all) * K * ob, kFill);
      for (size_t i = at; i < at + size_t(rows) * K; ++i) {
        const volatile float a = float(wq[0][i]) * ws[0][i / 64], b = float(wq[1][i]) * ws[1][i / 64];
        const volatile float v = a + b;
        const float vv = v;
        const uint16_t w = f32_to_bf16(vv);
        std::memcpy(want.data() + i * ob, f.out_f32 ? static_cast<const void*>(&vv) : &w, ob);
      }
      const size_t bad_sum = differ(read(out, uint8_t{}), want);
      std::printf("%s, %5u rows: pack %zu, sum %zu bytes or scales differ%s\n", name.c_str(), rows, bad, bad_sum,
                  other ? "; pack = pf_moe_i8_quant" : "");
      CHECK_EQ(bad, 0u);
      CHECK_EQ(bad_sum, 0u);
      if (bench && rows == 4096) {
        const l0::Mem x = filled(size_t(all) * K * (f.in_f32 ? 4 : 2));
        const auto time = [&](auto&& go) {
          double best = 1e9;
          for (int p = 0; p < 200; ++p) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 8; ++i) go();
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 8);
          }
          return best;
        };
        const double tp = time([&] { run(pack, groups, x.as<uint8_t>(), q[0].as<uint8_t>(), s[0].as<float>(), rows); });
        const double ts = time([&] {
          run(sum, groups, q[0].as<uint8_t>(), s[0].as<float>(), q[1].as<uint8_t>(), s[1].as<float>(), out.as<uint8_t>(), rows);
        });
        std::printf("%s, 4096 rows: pack %.1f us, sum %.1f us (host-timed, a launch and its wait)\n", name.c_str(), tp, ts);
      }
    }
  }
  return 0;
}
