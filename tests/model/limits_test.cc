// What each model's plug-in takes of its settings on one card and on two (model/limits.h), written out: the numbers
// limits_of works out from what a model states of itself. Host only.
#include <cstdio>
#include <optional>

#include "check.h"
#include "model/d1/limits.h"
#include "model/inkling2/limits.h"
#include "model/limits.h"
#include "model/mistral5/limits.h"
#include "model/muse15/limits.h"
#include "model/qwen38/limits.h"
#include "model/qwen4/limits.h"

namespace {
using model::Limits;
using model::SumForm;

struct Row {
  uint32_t rows, lanes, runs, requests;
  bool joined, trees;
  bool int8_l0, int8_l0_int8;   // the partial sums cross as int8 rows too
  bool split;
  uint32_t tile;
  std::optional<uint32_t> back{}, last{};
};

void takes(const char* model, const Limits& limits, uint32_t cards, const std::optional<Row>& want) {
  std::printf("%s, %u cards\n", model, cards);
  const model::SplitLimits* const s = limits.by.find(cards);
  CHECK_EQ(s != nullptr, want.has_value());
  if (!s) return;
  CHECK_EQ(s->rows_l0, want->rows);
  CHECK_EQ(s->rows_l0_int8, want->rows);
  CHECK_EQ(s->lanes, want->lanes);
  CHECK_EQ(s->runs, want->runs);
  CHECK_EQ(s->requests, want->requests);
  CHECK_EQ(s->joined, want->joined);
  CHECK_EQ(s->trees, want->trees);
  CHECK_EQ(s->split_l0, want->split);
  CHECK_EQ(s->split_l0_int8, want->split);
  CHECK_EQ(s->tile, want->tile);
  CHECK(s->back == want->back);
  CHECK(s->last == want->last);
  CHECK(s->sums_l0.has(SumForm::Bf16) && s->sums_l0_int8.has(SumForm::Bf16));
  CHECK_EQ(s->sums_l0.has(SumForm::Int8), want->int8_l0);
  CHECK_EQ(s->sums_l0_int8.has(SumForm::Int8), want->int8_l0_int8);
  CHECK(s->waits.has(model::Wait::Event) && s->waits.has(model::Wait::Word));
}
}  // namespace

int main() {
  constexpr std::nullopt_t none = std::nullopt;
  takes("Muse Glimmer 1.5", model::muse::kLimits, 1, Row{4096, 1, 8, 8, true, true, false, true, false, 0});
  takes("Muse Glimmer 1.5", model::muse::kLimits, 2, Row{4096, 8, 16, 16, true, true, false, true, true, 256});
  takes("Inkling 2 Mini", model::inkling2::kLimits, 1, Row{16384, 1, 8, 8, true, true, true, true, false, 0});
  takes("Inkling 2 Mini", model::inkling2::kLimits, 2, Row{16384, 8, 16, 16, true, true, true, true, true, 0, 3, 3});
  takes("Qwen3.8-27B", model::q38::kLimits, 1, Row{16384, 1, 16, 8, false, true, true, true, false, 0});
  takes("Qwen3.8-27B", model::q38::kLimits, 2, Row{16384, 2, 16, 16, false, true, true, true, true, 0});
  for (const Limits* const l : {&model::qwen4::kLimits, &model::qwen4::kFlashNextLimits}) {
    takes("Qwen4-35B-A3B, Qwen3.8-Flash-Next", *l, 1, Row{16384, 1, 8, 8, true, true, true, true, false, 0});
    takes("Qwen4-35B-A3B, Qwen3.8-Flash-Next", *l, 2, Row{16384, 4, 16, 16, false, true, true, true, true, 256, 11});
  }
  takes("Mistral 5", model::mistral5::kLimits, 1, Row{8192, 1, 8, 8, true, true, false, false, false, 0});
  takes("Mistral 5", model::mistral5::kLimits, 2, Row{8192, 8, 16, 16, true, true, false, false, false, 0});
  takes("d1", model::d1::kLimits, 1, Row{65536, 1, 8, 8, false, false, false, false, false, 0});
  takes("d1", model::d1::kLimits, 2, none);
  for (const Limits* const l : {&model::muse::kLimits, &model::inkling2::kLimits, &model::q38::kLimits, &model::qwen4::kLimits,
                                &model::qwen4::kFlashNextLimits, &model::mistral5::kLimits, &model::d1::kLimits})
    for (const uint32_t cards : {4u, 8u}) takes("every model", *l, cards, none);
  std::puts("limits_test OK");
  return 0;
}
