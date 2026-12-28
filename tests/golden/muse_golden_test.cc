// Golden gate for Muse Glimmer 1.5 (runtime::muse::MuseEngine and MuseTpEngine against tools/oracle/muse_ref.py dumps):
//   muse_golden_test <snapshot> <f32-golden.safetensors> [baseline:<bf16-golden.safetensors>]
//                    [spread:<f32-golden.safetensors>] --prompt <ids-file> [--prefill] [--w4a8] [--deterministic] [--tp]
//
// The judge is the fp32 run of the qat recipe. Its int8 activation codes round, so the judge does not reproduce
// itself row for row: the same recipe in another pass shape (`spread:`, the set qat-f32-reorder), its bf16 twin
// (`baseline:`) and the two-scale variant each sit at the same distance from it (prose, 75 rows: mean KL 0.034 to
// 0.047, the top id differs in 9 to 13 rows, row cosine median 0.9983 to 0.9986; code: mean KL 0.004 to 0.007, 0 rows).
// The engine is therefore held to what the reference holds itself to, on the generated rows, teacher-forced with the
// judge's ids:
//   * mean KL(judge || engine) at most kSpreadSlack times the larger of the twin's and the spread run's;
//   * rows whose id the judge's top is not: at most kSpreadSlack times the larger of theirs, plus kRowSlack;
//   * no such row where the judge's top two are kFarGap apart (the reference's own runs differ only below 1.44).
// And to the tight side the taps give, on the decode path's first kTapRows prompt rows:
//   * the embedding row equals the bf16 twin's within one bf16 ulp (the twin's equals the rounded judge's exactly);
//   * per layer, the residual's relative error against the judge, over the twin's own at that row and layer: the
//     median over the rows at most kTapMedian, any row at most kTapRow (two runs of the reference against each other:
//     median up to 1.58, a row up to 3.45). An error that adds 1.5 times the twin's own stands out: 3 % of the
//     residual at layer 0, 7 % at layers 2 to 4, 15 % from layer 15 on. Smaller errors are the kernels' byte tests'.
// `--tp` runs both cards (MuseTpEngine); its judge is the two-scale set qat-f32-split2.
// It also reads back and asserts every kernel binary:entry launched during the walk (docs/14-golden-gate.md). Exits 77
// (SKIP) when the snapshot or a golden file is absent, or `--tp` finds no two cards that reach each other's memory.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "golden/forced_judge.h"
#include "l0/context.h"
#include "model/muse15.h"
#include "runtime/muse/muse_engine.h"
#include "runtime/muse/muse_tp_engine.h"

namespace {

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  CHECK(f.good());
  std::vector<uint32_t> ids;
  for (uint32_t x; f >> x;) ids.push_back(x);
  CHECK(!ids.empty());
  return ids;
}

double f32_bf16_cos(const float* a, const uint16_t* b, size_t n) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = a[i], y = common::bf16_to_f32(b[i]);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

// What the reference's own runs measure (tools/oracle/README.md, "Muse Glimmer 1.5 text reference"): the bars.
constexpr double kSpreadSlack = 2.0;    // times the reference's own spread
constexpr uint32_t kRowSlack = 2;       // rows: 33 graded rows are a small sample
constexpr double kFarGap = 3.0;         // logits; the reference's runs pick another id only where the top two are < 1.44 apart
constexpr double kNoSpreadKl = 0.046;   // without a twin or a spread run: the largest mean KL of the three short prompts
constexpr uint32_t kTapRows = 64;
constexpr double kTapMedian = 2.5, kTapRow = 6.0;

// KL(judge || other) of two logits rows, natural log.
double row_kl(const float* j, const float* v, uint32_t n) {
  double mj = -INFINITY, mv = -INFINITY;
  for (uint32_t i = 0; i < n; ++i) {
    mj = std::max(mj, double(j[i]));
    mv = std::max(mv, double(v[i]));
  }
  double zj = 0, zv = 0;
  for (uint32_t i = 0; i < n; ++i) {
    zj += std::exp(double(j[i]) - mj);
    zv += std::exp(double(v[i]) - mv);
  }
  const double lj = mj + std::log(zj), lv = mv + std::log(zv);
  double kl = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const double pj = std::exp(double(j[i]) - lj);
    if (pj > 0) kl += pj * ((double(j[i]) - lj) - (double(v[i]) - lv));
  }
  return kl;
}

uint32_t row_argmax(const float* v, uint32_t n) {
  uint32_t best = 0;
  for (uint32_t i = 1; i < n; ++i)
    if (v[i] > v[best]) best = i;
  return best;
}

// |a - judge| / |judge| of one residual row, the judge's in fp32.
double rel_err(const uint16_t* a, const float* judge, size_t n) {
  double d = 0, r = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = common::bf16_to_f32(a[i]) - double(judge[i]);
    d += x * x;
    r += double(judge[i]) * judge[i];
  }
  return r > 0 ? std::sqrt(d / r) : 0.0;
}

// The distance of two bf16 values in representable steps (the same sign and both finite), else a large count.
uint32_t bf16_steps(uint16_t a, uint16_t b) {
  if ((a ^ b) & 0x8000u) return (a & 0x7fffu) + (b & 0x7fffu);
  return a > b ? a - b : b - a;
}

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

const std::set<std::string>& launched_of(runtime::muse::MuseEngine& e) { return e.launched_kernels(); }
const std::set<std::string>& launched_of(runtime::muse::MuseTpEngine& e) { return e.card(0).launched_kernels(); }

struct Run {
  std::string f32_path, bf16_path, spread_path, prompt_path;
  bool prefill = false, w4a8 = false, tp = false;
};

template <class Engine>
int run(Engine& eng, const Run& a) {
  const golden::Golden ref(a.f32_path);
  std::unique_ptr<golden::Golden> twin, spread;
  if (!a.bf16_path.empty()) twin = std::make_unique<golden::Golden>(a.bf16_path);
  if (!a.spread_path.empty()) spread = std::make_unique<golden::Golden>(a.spread_path);
  const std::vector<uint32_t> prompt = read_ids(a.prompt_path);
  const uint32_t gen = uint32_t(ref.dim("tokens", 1, 0));
  const uint32_t rows = uint32_t(ref.dim("logits", 2, 0));
  const uint32_t vocab = uint32_t(ref.dim("logits", 2, 1));
  CHECK_EQ(rows, prompt.size() + gen);
  CHECK_EQ(vocab, eng.desc().vocab);
  const uint32_t H = eng.desc().hidden, L = eng.desc().layers;
  const size_t T = prompt.size();
  const char* who = a.prefill ? (a.w4a8 ? "prefill l0-int8" : "prefill l0") : "decode";

  // The tight side: the taps of the first prompt rows against the judge's, beside the bf16 twin's own.
  const bool taps = !a.prefill && twin && ref.has("resid.L0") && twin->has("resid.L0");
  std::vector<std::vector<double>> ratio(L);   // [layer][row]: the engine's relative error over the twin's
  uint32_t embed_steps = 0, tap_rows = 0;
  uint32_t got = 0;
  std::vector<uint16_t> last_prompt_taps;
  if (a.prefill) {
    got = eng.prefill(prompt);
  } else {
    for (uint32_t i = 0; i < T; ++i) {
      got = eng.step(prompt[i], i);
      if (!taps || i >= kTapRows) continue;
      const std::vector<uint16_t> t = eng.taps();
      CHECK_EQ(t.size(), size_t(L + 1) * H);
      ++tap_rows;
      if (twin->has("embed")) {
        const uint16_t* e = twin->bf16("embed", T * H) + size_t(i) * H;
        for (uint32_t c = 0; c < H; ++c) embed_steps = std::max(embed_steps, bf16_steps(t[c], e[c]));
      }
      for (uint32_t l = 0; l < L; ++l) {
        const std::string key = "resid.L" + std::to_string(l);
        const float* j = ref.f32(key, T * H) + size_t(i) * H;
        const double e_eng = rel_err(t.data() + size_t(l + 1) * H, j, H);
        const double e_twin = rel_err(twin->bf16(key, T * H) + size_t(i) * H, j, H);
        ratio[l].push_back(e_twin > 0 ? e_eng / e_twin : (e_eng > 0 ? INFINITY : 1.0));
      }
    }
    last_prompt_taps = eng.taps();
  }
  bool taps_ok = true;
  if (tap_rows) {
    double worst_med = 0, worst_row = 0;
    uint32_t med_l = 0, row_l = 0;
    for (uint32_t l = 0; l < L; ++l) {
      const double med = median_of(ratio[l]), mx = *std::max_element(ratio[l].begin(), ratio[l].end());
      if (med > worst_med) worst_med = med, med_l = l;
      if (mx > worst_row) worst_row = mx, row_l = l;
      if (med > kTapMedian || mx > kTapRow)
        std::printf("  tap resid.L%u: error over the twin's, median x%.2f, worst row x%.2f  ** HIGH **\n", l, med, mx);
    }
    taps_ok = worst_med <= kTapMedian && worst_row <= kTapRow && embed_steps <= 1;
    std::printf("  taps, prompt rows 0..%u: embedding within %u bf16 ulp of the twin's (bar 1); residual error over the "
                "twin's own, per layer: median at most x%.2f (L%u, bar %.1f), a row at most x%.2f (L%u, bar %.1f)%s\n",
                tap_rows - 1, embed_steps, worst_med, med_l, kTapMedian, worst_row, row_l, kTapRow,
                taps_ok ? "" : "  ** FAIL **");
  }

  // Diagnostic: per-layer residual tap cosine at the last prompt row (decode path).
  if (!last_prompt_taps.empty() && ref.has("resid.L0")) {
    double min_cos = 1.0;
    uint32_t min_l = 0;
    for (uint32_t l = 0; l < L; ++l) {
      const std::string key = "resid.L" + std::to_string(l);
      const double c = f32_bf16_cos(ref.f32(key, T * H) + (T - 1) * H, last_prompt_taps.data() + size_t(l + 1) * H, H);
      if (c < min_cos) min_cos = c, min_l = l;
    }
    std::printf("  residual taps, last prompt row: %u layers, min cos=%.6f (L%u)\n", L, min_cos, min_l);
  }

  const float* ref_lg = ref.f32("logits", size_t(rows) * vocab);
  const float* twin_lg = twin ? twin->f32("logits", size_t(rows) * vocab) : nullptr;
  const float* spread_lg = spread ? spread->f32("logits", size_t(rows) * vocab) : nullptr;
  const int32_t* ref_tok = ref.i32("tokens", gen);
  golden::NearMiss rule;
  uint32_t exact = 0, graded = 0, miss = 0, far_miss = 0, twin_miss = 0, spread_miss = 0;
  double kl = 0, twin_kl = 0, spread_kl = 0, min_lcos = 1.0;
  std::vector<float> eng_row(vocab);
  for (uint32_t step = 0; step < gen; ++step) {
    eng.read_logits(eng_row);
    const size_t off = size_t(T - 1 + step) * vocab;
    const float* j_row = ref_lg + off;
    const golden::JudgedRow jr = golden::judge_row(j_row, vocab, vocab);
    min_lcos = std::min(min_lcos, golden::row_cos(j_row, eng_row.data(), vocab));
    ++graded;
    if (got == uint32_t(ref_tok[step])) ++exact;
    if (!jr.d.contains(got)) {
      ++miss;
      const bool far = jr.gap >= kFarGap;
      far_miss += far;
      std::printf("    row %u: the engine's id %u is not the judge's top %u (the judge's top two %.3f apart)%s\n", step, got,
                  jr.top, jr.gap, far ? "  ** FAR **" : "");
    }
    kl += row_kl(j_row, eng_row.data(), vocab);
    if (twin_lg) {
      twin_kl += row_kl(j_row, twin_lg + off, vocab);
      twin_miss += !jr.d.contains(row_argmax(twin_lg + off, vocab));
      rule.add(step, j_row, got, eng_row.data(), twin_lg + off, vocab, vocab, "Muse", /*quiet=*/true);
    }
    if (spread_lg) {
      spread_kl += row_kl(j_row, spread_lg + off, vocab);
      spread_miss += !jr.d.contains(row_argmax(spread_lg + off, vocab));
    }
    // Teacher-force the reference's token BEFORE advancing so later rows stay in the reference context.
    const uint32_t feed = uint32_t(ref_tok[step]);
    if (step + 1 < gen) got = eng.step(feed, uint32_t(T) + step);
    if (feed == 200001u || feed == 200008u) break;
  }
  kl /= graded;
  twin_kl /= graded;
  spread_kl /= graded;
  const double own_kl = (twin_lg || spread_lg) ? std::max(twin_kl, spread_kl) : kNoSpreadKl;
  const uint32_t own_miss = std::max(twin_miss, spread_miss);
  const double kl_bar = kSpreadSlack * own_kl;
  const uint32_t miss_bar = uint32_t(kSpreadSlack * own_miss) + kRowSlack;
  const bool spread_ok = kl <= kl_bar && miss <= miss_bar && far_miss == 0;

  // Read back and assert launched kernels (docs/14-golden-gate.md).
  const auto& launched = launched_of(eng);
  std::printf("  launched kernels (%zu entries):", launched.size());
  for (const std::string& k : launched) std::printf(" %s", k.c_str());
  std::printf("\n");
  CHECK(!launched.empty());
  if (a.tp) {
    CHECK(launched.count("muse_prep_M1_W2048_R8192_TP:muse_post_a_tp") == 1);
  } else {
    CHECK(launched.count("muse_argmax_stage1_M1:argmax_stage1") == 1);
    CHECK(launched.count("muse_argmax_stage2:argmax_stage2") == 1);
  }
  if (a.prefill) {
    const bool ran_pf = launched.count("muse_pf_gemm_fq4_A8_B1_S4:muse_pf_gemm_fq4") ||
                        launched.count("pf_gemm_T0_B16_RG8:pf_gemm") ||
                        launched.count("muse_pf_gemm_w4a8_RG8:muse_pf_gemm_w4a8");
    CHECK(ran_pf);
    if (a.w4a8) CHECK(launched.count("muse_pf_gemm_w4a8_RG8:muse_pf_gemm_w4a8") == 1);
  } else {
    CHECK(launched.count(a.tp ? "muse_attn_M1_T128_Q16KV1_F:muse_attn_decode"
                              : "muse_attn_M1_T128_Q32KV2_F:muse_attn_decode") == 1);
  }

  std::printf("  %s%s, %u generated rows: exact=%u, min logit cos=%.6f; mean KL %.4f (the twin's %.4f, the spread run's "
              "%.4f, bar %.4f); the judge's top is not the id in %u rows (the twin's %u, the spread run's %u, bar %u), "
              "%u of them with its top two %.1f apart (bar 0)%s\n",
              a.tp ? "two cards, " : "", who, graded, exact, min_lcos, kl, twin_kl, spread_kl, kl_bar, miss, twin_miss,
              spread_miss, miss_bar, far_miss, kFarGap, spread_ok ? "" : "  ** FAIL **");
  if (twin_lg) rule.verdict("Muse", who);   // the near-miss rule's line, beside the verdict above
  CHECK(taps_ok);
  CHECK(spread_ok);
  std::printf("muse_golden_test OK\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: muse_golden_test <snapshot> <f32-golden.safetensors> [baseline:<bf16-golden.safetensors>]"
                 " [spread:<f32-golden.safetensors>] --prompt <ids-file> [--prefill] [--w4a8] [--deterministic] [--tp]\n");
    return 2;
  }
  const std::string snap = argv[1];
  Run a;
  a.f32_path = argv[2];
  bool deterministic = false;
  for (int i = 3; i < argc; ++i) {
    const std::string s = argv[i];
    if (s.starts_with("baseline:")) a.bf16_path = s.substr(9);
    else if (s.starts_with("spread:")) a.spread_path = s.substr(7);
    else if (s == "--prompt" && i + 1 < argc) a.prompt_path = argv[++i];
    else if (s == "--prefill") a.prefill = true;
    else if (s == "--w4a8") a.w4a8 = true;
    else if (s == "--deterministic") deterministic = true;
    else if (s == "--tp") a.tp = true;
    else {
      std::fprintf(stderr, "unknown argument: %s\n", s.c_str());
      return 2;
    }
  }
  if (!std::filesystem::exists(snap + "/config.json") || !std::filesystem::exists(a.f32_path) ||
      (!a.bf16_path.empty() && !std::filesystem::exists(a.bf16_path)) ||
      (!a.spread_path.empty() && !std::filesystem::exists(a.spread_path)) || a.prompt_path.empty()) {
    std::printf("muse_golden_test: SKIP (missing snapshot, golden or --prompt)\n");
    return 77;
  }
  const uint32_t gen = uint32_t(golden::Golden(a.f32_path).dim("tokens", 1, 0));
  const uint32_t max_len = std::max<uint32_t>(4096, uint32_t(read_ids(a.prompt_path).size()) + gen + 64);
  if (a.tp) {
    if (l0::Context::gpu_count() < 2) {
      std::printf("muse_golden_test: SKIP (--tp needs two cards)\n");
      return 77;
    }
    l0::Context d0(0);
    l0::Context d1(d0, 1);
    if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
      std::printf("muse_golden_test: SKIP (--tp: the cards cannot reach each other's memory)\n");
      return 77;
    }
    runtime::muse::MuseTpEngine eng(d0, d1, snap, max_len, /*taps=*/!a.prefill, a.w4a8, deterministic);
    return run(eng, a);
  }
  l0::Context ctx(0);
  runtime::muse::MuseEngine eng(ctx, snap, max_len, /*taps=*/!a.prefill, a.w4a8, deterministic);
  return run(eng, a);
}
