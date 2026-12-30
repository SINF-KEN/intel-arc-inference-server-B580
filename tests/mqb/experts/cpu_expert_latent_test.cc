// The MXFP4 experts on the CPU (mqb/experts/cpu/expert_latent_run.h) against the card's twin (tests/kernels/latent_ref.h),
// bitwise: every sum of 1..8 rows, one thread, four and as many as serve, one to three experts in a call, the AVX2 loops and the AVX-512 ones where
// the CPU has them. And the tanh in those steps against the libm's.
// --bench [threads]: the time an expert, 64 of them back to back.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "check.h"
#include "kernels/latent_ref.h"
#include "model/mistral5/cpu_expert.h"
#include "mqb/experts/cpu/cpu_pick.h"

using namespace mqb::experts::cpu;
constexpr unsigned kH = latent_ref::kHidden, kI = latent_ref::kInter;

int main(int argc, char** argv) {
  double worst = 0;
  for (float x = 0.001f; x < 200.0f; x *= 1.001f) {
    const double want = 16.0 * std::tanh(double(x) / 16.0);
    worst = std::max(worst, std::fabs(common::clamped_tanh(x) - want) / want);
  }
  std::printf("16 tanh(x / 16): at most %.2g off\n", worst);
  CHECK(worst < 2.5e-7);
  CHECK_EQ(common::clamped_tanh(-1.0f), 0.0f);
  CHECK_EQ(common::clamped_tanh(1e30f), 16.0f);

  std::mt19937 rng(54);
  std::normal_distribution<float> of(0.0f, 1.0f);
  std::vector<std::vector<uint16_t>> x(8, std::vector<uint16_t>(kH));
  for (auto& r : x) {
    for (uint16_t& v : r) v = common::f32_to_bf16(of(rng));
    common::fp8_round_act(r.data(), kH);
  }
  const Expert& expert = model::mistral5::cpu_expert(kI);
  const ExpertFpMatrix up = latent_ref::matrix(kH, kI, rng), down = latent_ref::matrix(kI, kH, rng);
  std::vector<std::vector<float>> want;
  for (const auto& r : x) want.push_back(latent_ref::expert(up, down, r.data()));
  std::vector<Isa> isas{Isa::Avx2};
  if (cpu_has_avx512()) isas.push_back(Isa::Avx512);
  const auto whole_up = latent_ref::matrix(kH, 2 * kI, rng), whole_down = latent_ref::matrix(2 * kI, kH, rng);
  const auto whole = latent_ref::expert(whole_up, whole_down, x.front().data());
  for (const Isa isa : isas) {
    std::vector<float> got(kH);
    Job job;
    job.up = whole_up.words.data();
    job.down = whole_down.words.data();
    job.n = 1;
    job.x[0] = x.front().data();
    job.out[0] = got.data();
    model::mistral5::cpu_expert(2 * kI).run(&job, 1, nullptr, isa);
    CHECK(!std::memcmp(got.data(), whole.data(), kH * sizeof(float)));
  }
  for (const Isa isa : isas)
    for (const unsigned threads : {1u, 4u, 22u}) {
      Pool pool(threads);
      for (uint32_t turn = 0; turn < 3 * 8 * 40; ++turn) {   // a call right behind another: the threads are still awake
        const uint32_t count = 1 + turn % 3, n = 1 + turn / 3 % 8;
        std::vector<std::vector<float>> got(count * n, std::vector<float>(kH));
        std::vector<Job> jobs(count);
        const auto row = [&](uint32_t b, uint32_t r) { return (b * (8 - n) + r) % 8; };
        for (uint32_t b = 0; b < count; ++b) {
          jobs[b].up = up.words.data();
          jobs[b].down = down.words.data();
          jobs[b].n = n;
          for (uint32_t r = 0; r < n; ++r) {
            jobs[b].x[r] = x[row(b, r)].data();
            jobs[b].out[r] = got[b * n + r].data();
          }
        }
        expert.run(jobs.data(), count, &pool, isa);
        for (uint32_t b = 0; b < count; ++b)
          for (uint32_t r = 0; r < n; ++r) CHECK(!std::memcmp(got[b * n + r].data(), want[row(b, r)].data(), kH * 4));
      }
      std::printf("%s, %u threads: 1 to 8 rows bitwise\n", isa_name(isa), threads);
    }

  if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
    const unsigned threads = argc > 2 ? unsigned(std::atoi(argv[2])) : physical_cores();
    Pool pool(threads, pick_cpus(100));
    std::vector<ExpertFpMatrix> u, d;
    for (int e = 0; e < 64; ++e) {
      u.push_back(latent_ref::matrix(kH, kI, rng));
      d.push_back(latent_ref::matrix(kI, kH, rng));
    }
    std::vector<std::vector<float>> out(8, std::vector<float>(kH));
    for (const uint32_t n : {1u, 2u, 4u, 8u}) {
      std::vector<double> us;
      for (int rep = 0; rep < 9; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int e = 0; e < 64; ++e) {
          Job j;
          j.up = u[e].words.data();
          j.down = d[e].words.data();
          j.n = n;
          for (uint32_t r = 0; r < n; ++r) {
            j.x[r] = x[r].data();
            j.out[r] = out[r].data();
          }
          expert.run(&j, 1, &pool, best_isa());
        }
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 64);
      }
      std::sort(us.begin(), us.end());
      std::printf("%u threads, %u rows: %.1f us an expert\n", threads, n, us[4]);
    }
  }
}
