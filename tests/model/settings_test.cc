// The models' settings files (model/settings.h): each model's answers by split, held to the values the engine runs
// with, and the text they were compiled from held to the file as it stands; a split a file names no value for is
// refused; every measured value names its driver, card and day. Prints each value with what it rests on. A start sets
// the process's card memory from the model's value for its split and says so in one line. Host only.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <meta>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "check.h"
#include "cli/card_memory.h"
#include "common/jsonc_reflect.h"
#include "model/settings.h"

namespace {
using model::Settings;

// the draft behind the verify at `split`: from `least` to `most` requests; most 0: at no number
consteval bool behind(const Settings& s, uint32_t split, uint32_t least, uint32_t most) {
  const model::DraftBehind& b = s.choices.draft_behind_verify.at(split);
  for (uint32_t n = 1; n <= 64; ++n)
    if (b.has(n) != (most != 0 && n >= least && n <= most)) return false;
  return true;
}
static_assert(behind(model::kQwen38, 1, 2, 8) && behind(model::kQwen38, 2, 0, 0));
static_assert(behind(model::kQwen4, 1, 2, 8) && behind(model::kQwen4, 2, 9, 16));
static_assert(behind(model::kFlashNext, 1, 0, 0) && behind(model::kFlashNext, 2, 2, 16));
static_assert(behind(model::kInkling2, 1, 2, 4) && behind(model::kInkling2, 2, 2, 8));
static_assert(behind(model::kMuse15, 1, 2, 8) && behind(model::kMuse15, 2, 2, 16));

// the share of its plain speed no request falls below: a value for every number of cards a copy of the model lies on
consteval bool plain_shares(double share) {
  for (const Settings* s : model::kAllSettings)
    for (const uint32_t split : model::kSplits) {
      const model::PlainShare* const p = s->choices.plain_share.find(split);
      if ((s->splits.find(split) != nullptr) != (p != nullptr) || (p && p->share != share)) return false;
    }
  return true;
}
static_assert(plain_shares(0.65));
constexpr bool share_read(std::string_view text) { return common::jsonc::read<model::PlainShare>("share", text).ok; }
static_assert(share_read(R"({"share": 0, "source": {"basis": "estimate"}})") &&
              share_read(R"({"share": 1, "source": {"basis": "estimate"}})") &&
              !share_read(R"({"share": 1.01, "source": {"basis": "estimate"}})") &&
              !share_read(R"({"share": -0.1, "source": {"basis": "estimate"}})") &&
              !share_read(R"({"source": {"basis": "estimate"}})"));

// drafts with branches
static_assert(model::kQwen38.choices.draft_trees && model::kMuse15.choices.draft_trees);
static_assert(!model::kQwen4.choices.draft_trees && !model::kFlashNext.choices.draft_trees &&
              !model::kInkling2.choices.draft_trees);

// the weights' card memory with the driver's compression, on one card and on two
consteval bool compressed(const Settings& s, bool on) {
  return s.memory.compression.at(1).on == on && s.memory.compression.at(2).on == on;
}
static_assert(!compressed(model::kQwen38, true) && !compressed(model::kQwen4, true) && !compressed(model::kFlashNext, true));
static_assert(compressed(model::kInkling2, true) && compressed(model::kMuse15, true));

static_assert(model::kQwen38.name == "Qwen3.8-27B" && model::kQwen4.name == "Qwen4-35B-A3B" &&
              model::kFlashNext.name == "Qwen3.8-Flash-Next" && model::kInkling2.name == "Inkling 2 Mini" &&
              model::kMuse15.name == "Muse Glimmer 1.5");
// The tuning numbers: every file states each of them (a file without one stops the build), null where the model has
// none. `rows1`, `rows2`: the value on one card and on two, 0: no value there.
template <class T>
consteval bool rows_on(const std::optional<model::BySplit<T>>& v, uint32_t rows1, uint32_t rows2) {
  if (!v) return rows1 == 0 && rows2 == 0;
  const auto is = [&](uint32_t split, uint32_t rows) {
    const T* const t = v->find(split);
    return rows == 0 ? !t : t && t->rows == rows;
  };
  return is(1, rows1) && is(2, rows2) && !v->find(4) && !v->find(8);
}
static_assert(rows_on(model::kQwen4.prompt.direct_rows, 192, 192) && rows_on(model::kFlashNext.prompt.direct_rows, 192, 192) &&
              rows_on(model::kMuse15.prompt.direct_rows, 448, 320) && rows_on(model::kQwen38.prompt.direct_rows, 0, 0) &&
              rows_on(model::kInkling2.prompt.direct_rows, 0, 0) && rows_on(model::kD1.prompt.direct_rows, 0, 0));
static_assert(rows_on(model::kQwen4.prompt.recurrent_call_rows, 512, 1024) &&
              rows_on(model::kFlashNext.prompt.recurrent_call_rows, 256, 16384) &&
              rows_on(model::kQwen38.prompt.recurrent_call_rows, 256, 1024) &&
              rows_on(model::kMuse15.prompt.recurrent_call_rows, 0, 0) &&
              rows_on(model::kInkling2.prompt.recurrent_call_rows, 0, 0) &&
              rows_on(model::kD1.prompt.recurrent_call_rows, 0, 0));

// the models of the Qwen4 family: the shared block selection, short calls, host experts and the n-gram table
consteval bool qwen4_family(const Settings& s) {
  if (!s.prompt.selection || !s.prompt.short_calls || !s.experts || !s.ngram) return false;
  const model::Selection& sel = s.prompt.selection->at(2);
  const model::ShortCalls& calls = s.prompt.short_calls->at(2);
  return !s.prompt.selection->find(1) && sel.min_rows == 64 && sel.from == 32768 && !s.prompt.short_calls->find(1) &&
         calls.rows == 1024 && calls.from == 16384 && s.experts->copy_from_rows == 1280 && s.experts->copy_piece_mb == 24 &&
         s.ngram->reader_threads == 128 && s.ngram->cache_rows == 1048576;
}
consteval bool none_of_them(const Settings& s) {
  return !s.prompt.selection && !s.prompt.short_calls && !s.experts && !s.ngram;
}
static_assert(qwen4_family(model::kQwen4) && qwen4_family(model::kFlashNext));
static_assert(none_of_them(model::kQwen38) && none_of_them(model::kMuse15) && none_of_them(model::kInkling2) &&
              none_of_them(model::kD1));

static_assert(model::kQwen38.prompt.int8_bf16_rows->at(1).rows == 320 && !model::kQwen4.prompt.int8_bf16_rows &&
              !model::kFlashNext.prompt.int8_bf16_rows && !model::kMuse15.prompt.int8_bf16_rows &&
              !model::kInkling2.prompt.int8_bf16_rows && !model::kD1.prompt.int8_bf16_rows);
static_assert(std::ranges::all_of(model::kAllSettings, [](const Settings* s) { return s->requests_a_card == 8; }));

// a pairs_from stands under "2" alone, and a model names a split
constexpr bool splits_read(std::string_view text) { return common::jsonc::read<model::Splits>("splits", text).ok; }
static_assert(splits_read(R"({"1": {}, "2": {"pairs_from": 2}})") && !splits_read(R"({"1": {"pairs_from": 2}})") &&
              !splits_read("{}"));

// The width of a prompt chunk a start plans first, by the requests at once: the last entry that has the number.
consteval bool first_widths(const Settings& s, uint32_t one_card, uint32_t two, uint32_t two_several) {
  const model::Cut* const one = s.prompt.cut.find(1), *const pair = s.prompt.cut.find(2);
  for (uint32_t n = 1; n <= 16; ++n)
    if ((one ? one->start_rows(n) : 0) != one_card || (pair ? pair->start_rows(n) : 0) != (n == 1 ? two : two_several)) return false;
  return true;
}
static_assert(first_widths(model::kQwen38, 4096, 4096, 2048) && first_widths(model::kMuse15, 4096, 4096, 4096) &&
              first_widths(model::kInkling2, 4096, 4096, 4096) && first_widths(model::kQwen4, 2048, 2048, 2048) &&
              first_widths(model::kFlashNext, 2048, 2048, 2048) && first_widths(model::kMistral5, 2048, 2048, 2048) &&
              first_widths(model::kD1, 65536, 0, 0));
consteval bool widths_read(std::initializer_list<model::CutStart> width) {
  model::Cut c = model::kQwen38.prompt.cut.at(2);
  c.width = {};
  for (const model::CutStart& w : width) c.width.v[c.width.n++] = w;
  return c.refusal().empty();
}
static_assert(widths_read({{.rows = 4096}, {.rows = 2048, .requests = model::Requests{2, 16}}}) && !widths_read({}) &&
              !widths_read({{.rows = 0}}) && !widths_read({{.rows = 2048, .requests = model::Requests{2, 16}}}) &&
              !widths_read({{.rows = 4096}, {.rows = 2048}}));

// The curve of a prompt call's time (prices.calls_*) of a model that writes: the rounds read from it how long a call beside
// running answers is, so it has points wherever such a call may lie: at a prompt's short end, at about 256, 512, 1,024
// and 2,048 rows, and at the widest chunk of the pass.
constexpr bool curve(const common::jsonc::List<model::CallPrice, 24>& calls, uint32_t widest) {
  const auto near = [&](uint32_t from, uint32_t to) {
    return std::ranges::any_of(calls, [&](const model::CallPrice& c) { return c.rows >= from && c.rows <= to; });
  };
  return near(1, 64) && near(192, 320) && near(384, 640) && near(768, 1280) && near(1536, 2560) && near(widest, UINT32_MAX);
}
constexpr uint32_t widest(const auto& rows, const auto& wider) {
  uint32_t most = 0;
  for (const model::CutWidth& w : wider) most = std::max(most, w.rows);
  for (const model::CutRows& r : rows)
    if (wider.size() == 0) most = std::max(most, r.rows);
  return most;
}

// four and eight cards have no values yet: none is taken from a smaller split
static_assert(!model::kQwen4.memory.compression.find(4) && !model::kQwen4.choices.draft_behind_verify.find(8));

// every Source under `t`, with the path of the value it belongs to
template <class T, class F>
void sources(const T& t, const std::string& path, const F& f) {
  if constexpr (std::is_same_v<T, model::Source>) {
    f(path, t);
  } else if constexpr (common::jsonc::is_optional<T>) {
    if (t) sources(*t, path, f);
  } else if constexpr (common::jsonc::Keyed<T>) {
    for (size_t i = 0; i < T::kKeys.size(); ++i)
      if (t.v[i]) sources(*t.v[i], path + "." + std::to_string(T::kKeys[i]), f);
  } else if constexpr (std::is_class_v<T> && !std::is_same_v<T, std::string_view>) {
    template for (constexpr std::meta::info m : common::jsonc::members<T>()) {
      if constexpr (std::meta::type_of(m) == ^^model::Source)
        sources(t.[:m:], path, f);
      else
        sources(t.[:m:], path.empty() ? std::string(std::meta::identifier_of(m))
                                      : path + "." + std::string(std::meta::identifier_of(m)), f);
    }
  }
}
}  // namespace

// argv[1]: src/model. The text each model's values were compiled from is its file's as it stands.
int main(int argc, char** argv) {
  CHECK(argc == 2);
  const std::string root = argv[1];
  const auto same = [&](const char* dir, std::string_view compiled) {
    std::ifstream f(root + "/" + dir + "/config.jsonc", std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(f), {}};
    if (text != compiled) std::printf("%s/config.jsonc is not the text this program was compiled with\n", dir);
    return f && text == compiled;
  };
  namespace t = model::settings_text;
  CHECK(same("muse15", {t::kMuse15, sizeof t::kMuse15}));
  CHECK(same("qwen38", {t::kQwen38, sizeof t::kQwen38}));
  CHECK(same("qwen4", {t::kQwen4, sizeof t::kQwen4}));
  CHECK(same("flash_next", {t::kFlashNext, sizeof t::kFlashNext}));
  CHECK(same("inkling2", {t::kInkling2, sizeof t::kInkling2}));
  CHECK(same("mistral5", {t::kMistral5, sizeof t::kMistral5}));
  CHECK(same("d1", {t::kD1, sizeof t::kD1}));
  for (const Settings* s : model::kAllSettings)
    for (const uint32_t cards : {1u, 2u}) {
      const model::Prices* p = s->prices.find(cards);
      if (!p || p->steps.size() == 0) continue;
      const model::Cut& cut = s->prompt.cut.at(cards);
      const uint32_t l0 = std::max(2048u, widest(cut.rows, cut.wider));
      const uint32_t i8 = cut.wide_l0_int8 ? widest(cut.wide_l0_int8->rows, cut.wide_l0_int8->wider) : l0;
      if (!curve(p->calls_l0, l0) || !curve(p->calls_l0_int8, i8))
        std::printf("%.*s, %u cards: the curve of a prompt call has a gap\n", int(s->name.size()), s->name.data(), cards);
      CHECK(curve(p->calls_l0, l0) && curve(p->calls_l0_int8, i8));
    }
  uint32_t values = 0, measured = 0;
  for (const Settings* s : model::kAllSettings)
    sources(*s, "", [&](const std::string& path, const model::Source& src) {
      ++values;
      if (src.basis == model::Basis::Measured) {
        ++measured;
        CHECK(src.driver && !src.driver->empty() && src.card && !src.card->empty() && src.date && src.date->size() == 10);
        std::printf("%-20.*s %-32s measured: driver %.*s, %.*s, %.*s\n", int(s->name.size()), s->name.data(), path.c_str(),
                    int(src.driver->size()), src.driver->data(), int(src.card->size()), src.card->data(),
                    int(src.date->size()), src.date->data());
      } else {
        std::printf("%-20.*s %-32s estimate\n", int(s->name.size()), s->name.data(), path.c_str());
      }
    });
  // five models: three values on two splits and the exchange on two cards, and the row split of each prompt pass
  // that has one (Muse Glimmer 1.5 and Qwen3.8-27B one, the others both), the prices of the splits that have them and
  // their prompt calls' (nine);
  // and d1 on its one card and Mistral 5 Nano on one and two: compression, exchange, cut, the choice of the drafts and prices; and the prompt pass's
  // numbers: six for each model of the Qwen4 family, two for Muse Glimmer 1.5, four for Qwen3.8-27B; and the share of the
  // plain speed on each number of cards a model runs on (twelve)
  CHECK_EQ(values, 105u);
  CHECK(measured > 0 && measured < values);
  // at run time a split without a value throws with the split in the text
  bool threw = false;
  try {
    (void)model::kMuse15.memory.compression.at(4);
  } catch (const std::runtime_error& e) {
    threw = std::string_view(e.what()) == "the model's settings hold no value for 4 cards sharing one copy of it";
  }
  CHECK(threw);
  // a start: the model's value for its cards a copy becomes the process's, with its line
  CHECK(l0::weights_compressed());   // the driver's default until a start sets it
  cli::set_card_memory(model::kQwen4, cli::Parallel::Tp);
  CHECK(!l0::weights_compressed());
  cli::set_card_memory(model::kMuse15, cli::Parallel::Replica);
  CHECK(l0::weights_compressed());
  CHECK_EQ(cli::split_of(cli::Parallel::One), 1u);
  CHECK_EQ(cli::split_of(cli::Parallel::ReplicaTp), 2u);
  CHECK_EQ(cli::card_memory_line(true), std::string("card memory: with the driver's compression"));
  CHECK_EQ(cli::card_memory_line(false),
           std::string("card memory: the weights without the driver's compression (they are quantised and do not shrink, "
                       "and a step reads them faster so), all other memory with it"));
  std::printf("model_settings_test OK\n");
  return 0;
}
