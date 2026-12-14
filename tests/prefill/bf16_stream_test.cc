#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "l0/cmdlist.h"
#include "runtime/prefill/bf16_packed3.h"
#include "runtime/prefill/gemm_l0.h"

int main() {
  using namespace runtime::prefill;
  l0::Context ctx;
  auto imm = l0::CmdList::immediate(ctx);
  Context cx(ctx);
  KernelCache kc(ctx);
  // A nonzero column offset and the checkpoint's K. The eight-row kernel
  // must give the same floats as the 256-row DPAS chain across a tile edge.
  constexpr uint32_t k = 5120, n = 1024, pitch = n * 2, rows = 9;
  std::mt19937 rng(42);
  std::vector<uint16_t> input((256 + n) * k);
  for (auto& x : input) x = common::f32_to_bf16(float(int(rng() % 101) - 50) / 37);
  // Inject a few extreme exponent values to exercise escape lanes (code == 7).
  for (uint32_t r = 0; r < n; ++r) {
    input[(256 + r) * k + (r * 31) % k] = common::f32_to_bf16(1e-20f);
    input[(256 + r) * k + (r * 73 + 17) % k] = common::f32_to_bf16(-1e12f);
    input[(256 + r) * k + (r * 19 + 63) % k] = 0x8000u;  // -0.0
  }
  l0::Mem data(ctx, l0::MemKind::Device, input.size() * 2);
  imm.copy(data.ptr(), input.data(), data.size());
  l0::Mem output(ctx, l0::MemKind::Device, 256 * pitch * 4);
  const auto* x = data.as<uint16_t>();
  const auto* w = x + 256 * k;
  std::vector<float> ref(rows * pitch), got(rows * pitch);
  imm.fill(output.ptr(), 0, output.size());
  gemm_bf16_rows(cx, kc, 256, k, n, x, w, output.as<float>() + n, pitch);
  cx.wait();
  imm.copy(ref.data(), output.ptr(), ref.size() * 4);
  CHECK(ref[n] != 0.f);
  imm.fill(output.ptr(), 0, output.size());
  gemm_bf16_rows(cx, kc, rows, k, n, x, w, output.as<float>() + n, pitch);
  cx.wait();
  imm.copy(got.data(), output.ptr(), got.size() * 4);
  CHECK(got == ref);

  // Lossless Bf16Packed3 round-trip on CPU and GPU OpenCL kernel, plus fused AVX-512 GEMM parity.
  {
    CpuPool pool;
    const uint16_t* w_host = input.data() + 256 * k;
    std::vector<uint8_t> blob;
    const size_t cbytes = pack_bf16_3bit(pool, w_host, n, k, blob);
    CHECK(cbytes < size_t(n) * k * 2);

    // CPU bit-exact unpack
    std::vector<uint16_t> cpu_unpacked(size_t(n) * k, 0);
    unpack_bf16_3bit_cpu(blob.data(), cpu_unpacked.data());
    for (size_t i = 0; i < cpu_unpacked.size(); ++i) CHECK_EQ(cpu_unpacked[i], w_host[i]);

    // GPU OpenCL bit-exact unpack
    l0::Mem dev_blob(ctx, l0::MemKind::Device, cbytes, 64);
    l0::Mem dev_unpacked(ctx, l0::MemKind::Device, size_t(n) * k * 2, 64);
    imm.copy(dev_blob.ptr(), blob.data(), cbytes);
    imm.fill(dev_unpacked.ptr(), 0, dev_unpacked.size());
    cx.launch(kc("pf_unpack_bf16_3bit", "pf_unpack_bf16_3bit"), (n + 3u) / 4u, 1, 1,
              {PtrArg(dev_blob.ptr()), PtrArg(dev_unpacked.ptr()), arg_val(n), arg_val(k)});
    cx.wait();
    std::vector<uint16_t> gpu_unpacked(size_t(n) * k, 0);
    imm.copy(gpu_unpacked.data(), dev_unpacked.ptr(), gpu_unpacked.size() * 2);
    for (size_t i = 0; i < gpu_unpacked.size(); ++i) CHECK_EQ(gpu_unpacked[i], w_host[i]);

    // Fused CPU AVX-512 GEMM vs GPU DPAS across M=1, 4, 7, 8, 9, 16 (single-acc & dual-acc paths).
    std::vector<uint16_t> w_scaled(size_t(n) * k);
    for (auto& v : w_scaled) v = common::f32_to_bf16(float(int(rng() % 101) - 50) / 37);
    std::vector<uint8_t> blob_s;
    pack_bf16_3bit(pool, w_scaled.data(), n, k, blob_s);
    imm.copy(dev_unpacked.ptr(), w_scaled.data(), w_scaled.size() * 2);
    l0::Mem dev_blob_s(ctx, l0::MemKind::Device, blob_s.size(), 64);
    imm.copy(dev_blob_s.ptr(), blob_s.data(), blob_s.size());

    for (uint32_t m : {1u, 4u, 7u, 8u, 9u, 16u}) {
      imm.fill(output.ptr(), 0, output.size());
      gemm_bf16_rows(cx, kc, m, k, n, x, dev_unpacked.as<uint16_t>(), output.as<float>() + n, pitch);
      cx.wait();
      std::vector<float> gpu_y(size_t(m) * pitch, 0.f);
      imm.copy(gpu_y.data(), output.ptr(), gpu_y.size() * 4);

      std::vector<float> gpu_fused(size_t(m) * pitch, 0.f);
      if (m <= 8) {
        imm.fill(output.ptr(), 0, output.size());
        if (m == 1) {
          cx.launch(kc("pf_unpack_bf16_3bit", "pf_gemv_bf16_3bit_m1"), (n + 7u) / 8u, 1, 1,
                    {PtrArg(dev_blob_s.ptr()), PtrArg(x), PtrArg(output.as<float>() + n), arg_val(n), arg_val(k)});
        } else {
          cx.launch(kc("pf_unpack_bf16_3bit", "pf_gemv_bf16_3bit_m8"), (n + 7u) / 8u, 1, 1,
                    {PtrArg(dev_blob_s.ptr()), PtrArg(x), PtrArg(output.as<float>() + n), arg_val(m), arg_val(n),
                     arg_val(k), arg_val(pitch)});
        }
        cx.wait();
        imm.copy(gpu_fused.data(), output.ptr(), gpu_fused.size() * 4);
      }

      std::vector<float> cpu_p3(size_t(m) * pitch, 0.f), cpu_raw(size_t(m) * pitch, 0.f),
          cpu_batch(size_t(m) * pitch, 0.f);
      gemm_packed3_cpu(pool, blob_s.data(), input.data(), m, cpu_p3.data() + n, pitch);
      gemm_raw_bf16_cpu(pool, w_scaled.data(), n, k, input.data(), m, cpu_raw.data() + n, pitch);
      const Packed3Slice slices[2] = {{blob_s.data(), 0}, {blob_s.data(), n}};
      gemm_packed3_batch_cpu(pool, slices, 2, input.data(), m, cpu_batch.data(), pitch);

      double max_rel = 0.0;
      for (uint32_t r = 0; r < m; ++r) {
        for (uint32_t c = 0; c < n; ++c) {
          const float g = gpu_y[size_t(r) * pitch + n + c];
          const float p = cpu_p3[size_t(r) * pitch + n + c];
          const float rw = cpu_raw[size_t(r) * pitch + n + c];
          const float b0 = cpu_batch[size_t(r) * pitch + c];
          const float b1 = cpu_batch[size_t(r) * pitch + n + c];
          CHECK_EQ(b0, p);
          CHECK_EQ(b1, p);
          const double denom = std::max(1.0, double(std::abs(g)));
          max_rel = std::max(max_rel, std::abs(double(p - g)) / denom);
          max_rel = std::max(max_rel, std::abs(double(rw - g)) / denom);
          if (m <= 8) {
            const float gf = gpu_fused[size_t(r) * pitch + n + c];
            max_rel = std::max(max_rel, std::abs(double(gf - g)) / denom);
          }
        }
      }
      CHECK(max_rel < 1e-4);
    }

    // Lossless Bf16PackedPdep round-trip on CPU and GPU, plus bit-exact CPU GEMM & GPU GEMV parity.
    {
      std::vector<uint8_t> pdep_blob;
      const size_t pdep_bytes = pack_bf16_pdep(pool, w_host, n, k, pdep_blob);
      CHECK(pdep_bytes < size_t(n) * k * 2);

      std::vector<uint16_t> pdep_cpu_unpacked(size_t(n) * k, 0);
      unpack_bf16_pdep_cpu(pdep_blob.data(), pdep_cpu_unpacked.data());
      for (size_t i = 0; i < pdep_cpu_unpacked.size(); ++i) CHECK_EQ(pdep_cpu_unpacked[i], w_host[i]);

      l0::Mem dev_pdep(ctx, l0::MemKind::Device, pdep_bytes, 64);
      imm.copy(dev_pdep.ptr(), pdep_blob.data(), pdep_bytes);
      imm.fill(dev_unpacked.ptr(), 0, dev_unpacked.size());
      cx.launch(kc("pf_unpack_bf16_3bit", "pf_unpack_bf16_pdep"), (n + 3u) / 4u, 1, 1,
                {PtrArg(dev_pdep.ptr()), PtrArg(dev_unpacked.ptr()), arg_val(n), arg_val(k)});
      cx.wait();
      std::vector<uint16_t> pdep_gpu_unpacked(size_t(n) * k, 0);
      imm.copy(pdep_gpu_unpacked.data(), dev_unpacked.ptr(), pdep_gpu_unpacked.size() * 2);
      for (size_t i = 0; i < pdep_gpu_unpacked.size(); ++i) CHECK_EQ(pdep_gpu_unpacked[i], w_host[i]);

      std::vector<uint8_t> pdep_blob_s;
      pack_bf16_pdep(pool, w_scaled.data(), n, k, pdep_blob_s);
      l0::Mem dev_pdep_s(ctx, l0::MemKind::Device, pdep_blob_s.size(), 64);
      imm.copy(dev_pdep_s.ptr(), pdep_blob_s.data(), pdep_blob_s.size());

      for (uint32_t m : {1u, 4u, 7u, 8u, 9u, 16u}) {
        std::vector<float> cpu_p3(size_t(m) * pitch, 0.f), cpu_pd(size_t(m) * pitch, 0.f),
            cpu_pd_batch(size_t(m) * pitch, 0.f);
        gemm_packed3_cpu(pool, blob_s.data(), input.data(), m, cpu_p3.data() + n, pitch);
        gemm_pdep_cpu(pool, pdep_blob_s.data(), input.data(), m, cpu_pd.data() + n, pitch);
        const Packed3Slice slices[2] = {{pdep_blob_s.data(), 0}, {pdep_blob_s.data(), n}};
        gemm_pdep_batch_cpu(pool, slices, 2, input.data(), m, cpu_pd_batch.data(), pitch);
        for (uint32_t r = 0; r < m; ++r) {
          for (uint32_t c = 0; c < n; ++c) {
            CHECK_EQ(cpu_pd[size_t(r) * pitch + n + c], cpu_p3[size_t(r) * pitch + n + c]);
            CHECK_EQ(cpu_pd_batch[size_t(r) * pitch + c], cpu_p3[size_t(r) * pitch + n + c]);
            CHECK_EQ(cpu_pd_batch[size_t(r) * pitch + n + c], cpu_p3[size_t(r) * pitch + n + c]);
          }
        }
        if (m <= 8) {
          imm.fill(output.ptr(), 0, output.size());
          if (m == 1) {
            cx.launch(kc("pf_unpack_bf16_3bit", "pf_gemv_bf16_pdep_m1"), (n + 7u) / 8u, 1, 1,
                      {PtrArg(dev_pdep_s.ptr()), PtrArg(x), PtrArg(output.as<float>() + n), arg_val(n), arg_val(k)});
          } else {
            cx.launch(kc("pf_unpack_bf16_3bit", "pf_gemv_bf16_pdep_m8"), (n + 7u) / 8u, 1, 1,
                      {PtrArg(dev_pdep_s.ptr()), PtrArg(x), PtrArg(output.as<float>() + n), arg_val(m), arg_val(n),
                       arg_val(k), arg_val(pitch)});
          }
          cx.wait();
          std::vector<float> gpu_pdep(size_t(m) * pitch, 0.f);
          imm.copy(gpu_pdep.data(), output.ptr(), gpu_pdep.size() * 4);
          double max_rel = 0.0;
          for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t c = 0; c < n; ++c) {
              const float ref_v = cpu_p3[size_t(r) * pitch + n + c];
              const float got_v = gpu_pdep[size_t(r) * pitch + n + c];
              max_rel = std::max(max_rel, std::abs(double(got_v - ref_v)) / std::max(1.0, double(std::abs(ref_v))));
            }
          }
          CHECK(max_rel < 1e-4);
        }
      }
    }
  }

  // The checkpoint's separate gate and up rows vs the existing interleaved layout.
  constexpr uint32_t width = 17408;
  std::vector<float> separate(rows * width * 2), interleaved(separate.size());
  for (uint32_t m = 0; m < rows; ++m)
    for (uint32_t i = 0; i < width; ++i) {
      const auto base = m * width * 2, g = (i / 16) * 32 + i % 16;
      for (uint32_t side = 0; side < 2; ++side)
        interleaved[base + g + 16 * side] = separate[base + i + width * side] =
            float(int(rng() % 1001) - 500) / 100;
    }
  const auto run = [&](const char* variant, const std::vector<float>& src) {
    imm.copy(output.ptr(), src.data(), src.size() * 4);
    cx.launch(kc(variant, "pf_silu_mul"), 5, rows, 1, {PtrArg(output.ptr()), PtrArg(data.ptr()), arg_val(rows)});
    cx.wait();
    std::vector<uint16_t> result(rows * width);
    imm.copy(result.data(), data.ptr(), result.size() * 2);
    return result;
  };
  CHECK(run("pf_silu_mul", interleaved) == run("pf_silu_mul_separate", separate));
  std::puts("bf16_stream_test OK");
}
