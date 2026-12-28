// muse_sm_fq4.cl's muse_sm_fq4 (every linear of Muse Glimmer 1.5's decode step, verify lists and drafter) on the card:
// each shape the engines launch, one card's and a card of two's, in the binary they pick for it (the K split of 3 or 4,
// the form for up to 8 rows and the one for more).
//
//   - Row counts: a row's output bits are the same alone (one row, the plain step's launch) and as any row of a list of
//     2, 3, 4, 5, 8, 9, 13 and 16 rows, so also the same in the two binaries of a shape; of 17, 24, 31 and 32 rows too
//     where the 32-row binary exists.
//   - The format: every row against a host reference in double over the trained bf16 weights (common/fq4.h
//     Fq4Packed::bf16_at, w = bf16((q + offset) x scale)) and the qat recipe's activations (act_int8 /
//     act_int8_value). Bound: 1e-4 of the row's sum of |w x| (fp32 accumulation over up to 19,968 k). Wide outputs are
//     referenced on a subset of columns that reaches every sub-group lane.
//
// --time: each shape's launch at 16, 24 and 32 rows, where the 32-row binary exists.
//
// The weights are a random packed fractional_q4 linear repacked by loader::muse_repack_rows.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/fq4.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"

namespace {

constexpr uint32_t kRows = 32;

struct Src {
  uint32_t K, N;
  std::vector<uint8_t> codes;
  std::vector<uint16_t> scale, offset;
  common::Fq4Packed view() const { return {K, N, codes.data(), scale.data(), offset.data()}; }
};

Src random_src(uint32_t K, uint32_t N, uint32_t seed) {
  Src s{K, N, std::vector<uint8_t>(size_t(N) * K / 2), {}, {}};
  std::mt19937_64 rng(seed);
  for (size_t i = 0; i < s.codes.size(); i += 8) {
    const uint64_t r = rng();
    std::memcpy(&s.codes[i], &r, std::min<size_t>(8, s.codes.size() - i));
  }
  std::uniform_real_distribution<float> sc(2e-3f, 2e-2f), of(-15.0f, 0.0f);
  s.scale.resize(size_t(N) * K / 256);
  s.offset.resize(s.scale.size());
  for (size_t i = 0; i < s.scale.size(); ++i) {
    s.scale[i] = common::f32_to_f16_rne(sc(rng));
    s.offset[i] = common::f32_to_f16_rne(of(rng));
  }
  return s;
}

// kRows rows of K bf16 values through the qat int8 activation, as the linear reads them: [kRows][K].
std::vector<uint16_t> act_rows(uint32_t K) {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> raw(K), x(size_t(kRows) * K);
  std::vector<int8_t> c(K);
  for (uint32_t r = 0; r < kRows; ++r) {
    const float gain = 0.25f * float(r + 1);   // every row its own scale
    for (auto& v : raw) v = common::f32_to_bf16(gain * nd(rng));
    const uint16_t s = common::act_int8(raw.data(), K, c.data());
    for (uint32_t k = 0; k < K; ++k) x[size_t(r) * K + k] = common::act_int8_value(raw[k], c[k], s);
  }
  return x;
}

struct Shape {
  uint32_t K, N;
  bool ks3;
  const char* name;
};

}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
  // runtime::muse::MuseEngine::gemv's choice: the K split of 3 for q|k|v|g on one card and for down on a card of two
  const Shape shapes[] = {{6656, 8704, true, "q|k|v|g"},       {4096, 6656, false, "o_proj"},
                          {6656, 39936, false, "gate|up"},     {19968, 6656, false, "down"},
                          {6656, 202048, false, "lm_head"},    {6656, 4352, false, "q|k|v|g, 2 cards"},
                          {2048, 6656, false, "o_proj, 2 cards"}, {9984, 6656, true, "down, 2 cards"},
                          {9984, 6656, false, "down, 2 cards, 32 rows"},   // an engine with lists of 32 rows
                          {6656, 19968, false, "gate|up, 2 cards"}, {6656, 101024, false, "lm_head, 2 cards"}};
  l0::Context ctx(0);
  l0::Queue q(ctx);
  l0::Fence fence(q);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  size_t bad = 0;
  std::printf("%-22s %6s %7s %14s %14s\n", "linear", "K", "N", "rows differing", "max err/bound");
  for (const Shape& sh : shapes) {
    const Src src = random_src(sh.K, sh.N, sh.K * 7919u + sh.N);
    const std::vector<uint16_t> x = act_rows(sh.K);
    loader::MuseHostLinear lin;
    loader::muse_linear_init(sh.K, sh.N, lin);
    loader::muse_repack_rows(src.view(), sh.N, 0, lin);
    l0::Mem wb(ctx, l0::MemKind::Device, lin.codes.size() * 4), sb(ctx, l0::MemKind::Device, lin.scale.size() * 2),
        ob(ctx, l0::MemKind::Device, lin.offset.size() * 2), xb(ctx, l0::MemKind::Device, x.size() * 2),
        cb(ctx, l0::MemKind::Device, size_t(kRows) * sh.N * 4);
    imm.copy(wb.ptr(), lin.codes.data(), lin.codes.size() * 4);
    imm.copy(sb.ptr(), lin.scale.data(), lin.scale.size() * 2);
    imm.copy(ob.ptr(), lin.offset.data(), lin.offset.size() * 2);
    l0::Module mod8(ctx, kernels::path(sh.ks3 ? "muse_sm_fq4_KS3_M8" : "muse_sm_fq4_M8"));
    l0::Module mod16(ctx, kernels::path(sh.ks3 ? "muse_sm_fq4_KS3_M16" : "muse_sm_fq4"));
    std::optional<l0::Module> mod32;
    const std::string p32 = kernels::path(sh.ks3 ? "muse_sm_fq4_KS3_M32" : "muse_sm_fq4_KS4_M32");
    if (std::filesystem::exists(p32)) mod32.emplace(ctx, p32);
    // one card's shapes, o_proj's and down's halves: the form of two column tiles a sub-group, grid N / 32
    const std::string pairs = kernels::path("muse_sm_fq4_KS4_M32_C2");
    const bool paired = !sh.ks3 && sh.N != 4352 && sh.N != 19968 && sh.N != 101024 && std::filesystem::exists(pairs);
    if (paired) mod32.emplace(ctx, pairs);
    double us = 0;   // the last launch
    // rows [r0, r0 + M) of x as a list of M rows, in the binary the engine takes at M
    auto run = [&](uint32_t r0, uint32_t M) {
      imm.copy(xb.ptr(), x.data() + size_t(r0) * sh.K, size_t(M) * sh.K * 2);
      imm.fill(cb.ptr(), 0u, size_t(kRows) * sh.N * 4);
      l0::Kernel k = (M <= 8 ? mod8 : M <= 16 ? mod16 : *mod32).kernel("muse_sm_fq4");
      k.group_size(sh.ks3 ? 48u : 64u);
      k.arg_ptr(0, xb.ptr());
      k.arg_ptr(1, wb.ptr());
      k.arg_ptr(2, sb.ptr());
      k.arg_ptr(3, ob.ptr());
      k.arg_ptr(4, cb.ptr());
      k.arg(5, M);
      k.arg(6, sh.K);
      k.arg(7, sh.N);
      k.arg(8, 0u);
      k.arg(9, sh.N);
      l0::CmdList list = l0::CmdList::regular(ctx);
      list.launch(k, sh.N / (paired && M > 16 ? 32 : 16), 1, 1);
      list.close();
      const auto t0 = std::chrono::steady_clock::now();
      q.execute(list, &fence);
      fence.wait();
      us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      std::vector<float> out(size_t(M) * sh.N);
      imm.copy(out.data(), cb.ptr(), out.size() * 4);
      return out;
    };
    if (timing) {
      const uint32_t sizes[] = {16, 24, 32};
      std::vector<double> t[3];
      for (int i = 0; i < 25; ++i)
        for (int j = 0; j < (mod32 ? 3 : 1); ++j) {
          (void)run(0, sizes[j]);
          if (i >= 4) t[j].push_back(us);
        }
      std::printf("%-22s %6u %7u", sh.name, sh.K, sh.N);
      for (int j = 0; j < (mod32 ? 3 : 1); ++j) {
        std::ranges::sort(t[j]);
        std::printf("   %u rows %8.1f us", sizes[j], t[j][t[j].size() / 2]);
      }
      std::printf("\n");
      continue;
    }
    // every row alone: the plain step's launch
    std::vector<float> one(size_t(kRows) * sh.N);
    for (uint32_t r = 0; r < kRows; ++r) {
      const std::vector<float> o = run(r, 1);
      std::copy(o.begin(), o.end(), one.begin() + size_t(r) * sh.N);
    }
    size_t rows_bad = 0;
    for (const uint32_t M : {2u, 3u, 4u, 5u, 8u, 9u, 13u, 16u, 17u, 24u, 31u, 32u}) {
      if (M > 16 && !mod32) break;
      // the list's first row is row kRows - M, so a row sits at another place in every list size
      const uint32_t r0 = kRows - M;
      const std::vector<float> o = run(r0, M);
      for (uint32_t r = 0; r < M; ++r) {
        if (std::memcmp(o.data() + size_t(r) * sh.N, one.data() + size_t(r0 + r) * sh.N, size_t(sh.N) * 4) != 0) {
          if (rows_bad++ < 5)
            std::fprintf(stderr, "%s: row %u of a %u-row list differs from the row alone\n", sh.name, r, M);
        }
      }
    }
    // the format: columns n0, n0 + step, ... (an odd step reaches every lane of the 16-column groups)
    const uint32_t step = std::max(1u, sh.N / 8192u) | 1u;
    const common::Fq4Packed w = src.view();
    const unsigned T = std::max(1u, std::thread::hardware_concurrency());
    std::vector<double> worst_t(T, 0.0);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < T; ++t)
      th.emplace_back([&, t] {
        std::vector<float> wf(sh.K);
        for (uint32_t n = t * step; n < sh.N; n += T * step) {
          for (uint32_t k = 0; k < sh.K; ++k) wf[k] = common::bf16_to_f32(w.bf16_at(n, k));
          for (uint32_t r = 0; r < kRows; ++r) {
            double a = 0, m = 0;
            for (uint32_t k = 0; k < sh.K; ++k) {
              const double p = double(wf[k]) * common::bf16_to_f32(x[size_t(r) * sh.K + k]);
              a += p;
              m += std::fabs(p);
            }
            worst_t[t] = std::max(worst_t[t], std::fabs(one[size_t(r) * sh.N + n] - a) / (1e-4 * m + 1e-30));
          }
        }
      });
    for (auto& t : th) t.join();
    const double worst = *std::max_element(worst_t.begin(), worst_t.end());
    std::printf("%-22s %6u %7u %14zu %14.2e\n", sh.name, sh.K, sh.N, rows_bad, worst);
    bad += rows_bad + (worst <= 1.0 ? 0 : 1);
  }
  CHECK_EQ(bad, size_t(0));
  std::puts("muse_sm_fq4_test OK");
  return 0;
}
