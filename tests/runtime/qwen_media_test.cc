// Qwen3.8-27B's images in runtime::Engine: a request's M-RoPE positions and injected embedding rows
// (runtime::PromptMedia) through the prompt pass and the decode lists, on one card and tp.
//   qwen_media_test <checkpoint> [one|tp ...] [--mtp]
// The real checkpoint (any model runtime::Engine serves: Qwen3.8-27B), loaded as
// b70-serve loads it (int8 head, max_len 16384); each mode named (default: one, then tp when two cards with peer
// access are present; tp is Qwen3.8's) gets its engine in turn. `--mtp` loads the MTP head, so the decode lists are the
// verify and commit lists. SKIP 77 without the checkpoint or a card (or without two for tp). What it checks, per mode
// (a text prompt, then the prompt with 64 image pad ids at 200):
//   0. an engine loaded without the vision tower (loader::LoadedModel::mrope off: the plain builds, what b70-serve
//      binds without --vision) refuses images; its text run is kept, and the engine is dropped before the next load
//   1. text, on the engine loaded with the tower (the _MR builds): set_media(null), media with every position equal to
//      the index, and step 0's run give the same logits row and ids bit for bit (the _MR kernels at identity positions
//      are the plain kernels' bits)
//   2. image: the media's rows over the pads and 3D positions (an 8 x 8 merged grid at 200, the text after it at
//      208 + i): the prompt cut at a block end inside the image (232), before it (200) and after it (264), through two
//      prefill calls (the second starts at the cut: a prefix-cache restore leaves base anywhere), against the one-call
//      prefill: the logits' cosine distance and the first ids; bitwise where the chunks fall in the same GEMM classes
//      (printed). The rows alone and the 3D positions alone are cut at 232 too, printed to name the part a failed
//      cut is.
//   3. decode: the first ids after the prompt (decode lists at p + shift) against the prompt + those ids prefilled in
//      one call (positions p + shift from the media's shift): the next id and the logits' distance
//      Both distances are held to kTol, or to kNoise x the same check on the same ids read as text (no media) where
//      that is larger: the bar is what chunking and decode cost this model without images (decode's also takes
//      the mode's largest text cut: one text decode is a loose sample on the int8 cache). The ids are held too,
//      unless the text run's own ids moved under the same cut (a near tie).
//   4. the media is used: the same rows with identity positions, and the 3D positions without the rows, are not
//      the image run's row bit for bit (one call each; the distances printed)
//   5. a request after set_media(null) and reset() gives step 1's text row bit for bit (nothing is held over)
// Across modes the one-card image run's row is the bar for tp: kTol, or kNoise x the two modes' text runs apart.
// kTol: Qwen4-35B-A3B's image cuts are 0.0018 to 0.0033 apart in its own test (bf16, one card and tp).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "model/qwen35.h"
#include "runtime/engine.h"
#include "runtime/prompt_media.h"
#include "runtime/tp_engine.h"

namespace {
using Ids = std::vector<uint32_t>;
constexpr uint32_t kPad = 248056;   // <|image_pad|>
constexpr uint32_t kImageAt = 200, kGrid = 8, kPads = kGrid * kGrid;   // an 8 x 8 merged grid
constexpr uint32_t kGen = 8, kMaxLen = 16384;
constexpr double kTol = 5e-3;   // cosine distance between two chunkings of one prompt (and of two modes)
constexpr double kNoise = 2.0;  // or this many times the same check on the same ids read as text
constexpr loader::LmHeadForm kHead = loader::LmHeadForm::Int8;

double distance(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t v = 0; v < a.size(); ++v) {
    dot += double(a[v]) * b[v];
    na += double(a[v]) * a[v];
    nb += double(b[v]) * b[v];
  }
  return 1 - dot / std::sqrt(na * nb);
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}
std::string g3(double d) {
  char s[32];
  std::snprintf(s, sizeof s, "%.3g", d);
  return s;
}

// the image prompt: text ids around kPads pad ids, and its media
struct ImagePrompt {
  Ids ids;
  std::shared_ptr<const runtime::PromptMedia> media;       // rows + 3D positions
  std::shared_ptr<const runtime::PromptMedia> only_rows;   // rows at identity positions
  std::shared_ptr<const runtime::PromptMedia> only_pos;    // 3D positions without the rows
};
ImagePrompt image_prompt(const Ids& text, uint32_t hidden) {
  ImagePrompt p;
  p.ids.assign(text.begin(), text.begin() + kImageAt);
  p.ids.insert(p.ids.end(), kPads, kPad);
  p.ids.insert(p.ids.end(), text.begin() + kImageAt, text.begin() + 400);
  const uint32_t end = kImageAt + kPads;   // the first token after the image
  auto m = std::make_shared<runtime::PromptMedia>();
  for (uint32_t t = 0; t < end; ++t) {
    if (t < kImageAt) {
      m->pos.push_back({t, t, t});
    } else {
      const uint32_t r = (t - kImageAt) / kGrid, c = (t - kImageAt) % kGrid;
      m->pos.push_back({kImageAt, kImageAt + r, kImageAt + c});
    }
  }
  m->shift = int32_t(kImageAt + kGrid) - int32_t(end);   // the text after the image continues at s + max(rows, cols)
  std::vector<uint16_t> rows;
  uint32_t lcg = 12345;
  for (uint32_t i = 0; i < kPads * hidden; ++i) {   // bf16 words of uniform [-0.1, 0.1)
    lcg = lcg * 1664525u + 1013904223u;
    const float f = (float(lcg >> 8) / float(1u << 24) - 0.5f) * 0.2f;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    rows.push_back(uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16));
  }
  m->rows.emplace_back(kImageAt, std::make_shared<const std::vector<uint16_t>>(std::move(rows)));
  p.media = m;
  auto r = std::make_shared<runtime::PromptMedia>();   // rows at identity positions
  for (uint32_t t = 0; t < end; ++t) r->pos.push_back({t, t, t});   // given: set_media keeps rows inside the positions
  r->rows = m->rows;
  p.only_rows = r;
  auto q = std::make_shared<runtime::PromptMedia>(*m);   // positions without the rows
  q->rows.clear();
  p.only_pos = q;
  return p;
}

struct Row {
  std::vector<float> logits;   // the prompt's last row
  Ids ids;                     // the first kGen ids
};
struct OneCard {   // the one-card mode's image run, and its run of the same ids as text (tp's bar)
  Row img, flat;
};

// the engines' logits rows: Engine's prompt pass leaves its last row in the prefill scratch and a decode step its row
// in the decode buffers (the first card run read the decode buffer after prefill: the previous run's last step, NaN
// before any), the two-card engine's read gives whichever ran last
std::vector<float> read_logits(runtime::Engine& e, l0::CmdList& imm, bool prompt) {
  std::vector<float> row(model::Qwen35::kVocab);
  const l0::Mem& from = prompt ? e.prefill_scratch()->logits : e.buffers().logits;
  imm.copy(row.data(), from.ptr(), row.size() * sizeof(float));
  return row;
}
std::vector<float> read_logits(runtime::TpEngine& e, l0::CmdList&, bool) { return e.read_logits(); }

template <class E>
Row run(E& e, l0::CmdList& imm, const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids,
        const std::vector<uint32_t>& cuts, uint32_t used) {
  e.set_media(media);
  e.reset();
  uint32_t from = 0;
  for (const uint32_t cut : cuts) {
    e.prefill(Ids(ids.begin() + from, ids.begin() + cut));
    from = cut;
  }
  e.prefill(Ids(ids.begin() + from, ids.end()));
  Row r;
  r.logits = read_logits(e, imm, true);
  r.logits.resize(used);
  r.ids = e.generate(kGen);
  return r;
}

// 0. the text run of an engine loaded without the vision tower, which refuses images
template <class E>
Row text_off(const char* mode, E& e, l0::CmdList& imm, const Ids& text, uint32_t used, bool& ok) {
  bool refused = false;
  try {
    e.set_media(std::make_shared<runtime::PromptMedia>());
  } catch (const std::logic_error&) {
    refused = true;
  }
  std::printf("  %-4s %-58s %s\n", mode, "vision off: set_media refuses images", refused ? "ok" : "FAIL");
  ok = ok && refused;
  return run(e, imm, nullptr, Ids(text.begin(), text.begin() + 400), {}, used);
}

template <class E>
bool check_mode(const char* mode, E& e, l0::CmdList& imm, const Ids& text, uint32_t hidden, uint32_t used,
                const Row& off, OneCard* one_card) {
  bool ok = true;
  const auto say = [&](bool good, const std::string& what, double d, bool bits) {
    std::printf("  %-4s %-58s %s distance %.3g%s\n", mode, what.c_str(), good ? "ok  " : "FAIL", d,
                bits ? "  (bit-equal)" : "");
    ok = ok && good;
  };
  // a number printed beside the checks, held to nothing
  const auto note = [&](const std::string& what, double d) {
    std::printf("  %-4s %-58s      distance %.3g\n", mode, what.c_str(), d);
  };
  // two runs bit for bit, logits and ids; the distance printed is theirs
  const auto same = [&](const Row& a, const Row& b, const std::string& what) {
    const bool bits = same_bits(a.logits, b.logits), ids = a.ids == b.ids;
    say(bits && ids, ids ? what : what + " (the ids differ)", distance(a.logits, b.logits), bits);
  };
  const auto first4 = [](const Ids& a, const Ids& b) { return std::equal(a.begin(), a.begin() + 4, b.begin()); };
  // 1. text
  const Ids tp(text.begin(), text.begin() + 400);
  const Row plain = run(e, imm, nullptr, tp, {}, used);
  auto identity = std::make_shared<runtime::PromptMedia>();
  for (uint32_t t = 0; t < tp.size(); ++t) identity->pos.push_back({t, t, t});
  same(plain, run(e, imm, identity, tp, {}, used), "text: identity media == no media");
  same(off, plain, "text: vision off (plain builds) == vision on, no media");
  // 2. image, then the rows alone and the positions alone cut inside it; `flat`: the same ids read as text, the bar's
  const ImagePrompt ip = image_prompt(text, hidden);
  const Row img = run(e, imm, ip.media, ip.ids, {}, used);
  const Row flat = run(e, imm, nullptr, ip.ids, {}, used);
  const Row rows_only = run(e, imm, ip.only_rows, ip.ids, {}, used);
  const Row pos_only = run(e, imm, ip.only_pos, ip.ids, {}, used);
  double text_cuts = 0;   // the largest distance a cut moved the text run
  struct Cut {
    const char* what;
    const std::shared_ptr<const runtime::PromptMedia>* media;
    const Row* whole;
    uint32_t at;
  };
  for (const Cut& c : {Cut{"image", &ip.media, &img, 232}, Cut{"image", &ip.media, &img, 200},
                       Cut{"image", &ip.media, &img, 264}, Cut{"image rows alone", &ip.only_rows, &rows_only, 232},
                       Cut{"image positions alone", &ip.only_pos, &pos_only, 232}}) {
    const Row r = run(e, imm, *c.media, ip.ids, {c.at}, used), t = run(e, imm, nullptr, ip.ids, {c.at}, used);
    const double d = distance(r.logits, c.whole->logits), dt = distance(t.logits, flat.logits);
    text_cuts = std::max(text_cuts, dt);
    const std::string what =
        std::string(c.what) + ": cut at " + std::to_string(c.at) + " vs one call (as text " + g3(dt) + ")";
    if (c.whole != &img) {   // a part alone: names the part when an image cut fails
      note(what, d);
      continue;
    }
    // the first ids too, unless the text run's moved under the same cut (a near tie: the ids are noise there)
    say(d <= std::max(kTol, kNoise * dt) && (first4(r.ids, img.ids) || !first4(t.ids, flat.ids)), what, d,
        same_bits(r.logits, img.logits));
  }
  // 3. decode lists at p + shift against the prompt prefilled with those ids
  {
    // the row after three decode steps (the one that decided ids[3]) against the prompt + ids[0..2] prefilled: the
    // prompt alone first, since run() also steps kGen ids and two generate() calls are one stream
    const auto decode3 = [&](const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids) {
      e.set_media(media);
      e.reset();
      e.prefill(ip.ids);
      e.generate(3);
      std::vector<float> after3 = read_logits(e, imm, false);
      after3.resize(used);
      Ids longer = ip.ids;
      longer.insert(longer.end(), ids.begin(), ids.begin() + 3);
      const Row l = run(e, imm, media, longer, {}, used);
      return std::pair{distance(l.logits, after3), l.ids[0] == ids[3]};
    };
    const auto [d, next] = decode3(ip.media, img.ids);
    const auto [dt, text_next] = decode3(nullptr, flat.ids);
    // the text twin is one sample of decode against prefill, and on the int8 cache it is a loose one (0.043 one
    // card, 0.119 tp, the same prompt on Qwen4-35B-A3B): the bar takes the mode's text cuts too
    say(d <= std::max(kTol, kNoise * std::max(dt, text_cuts)) && (next || !text_next),
        "decode: 3 steps at p + shift vs the prompt + 3 ids prefilled (as text " + g3(dt) + ")", d, false);
  }
  // 4. the media is used: the rows at identity positions and the 3D positions without the rows each change the image
  //    run's row. One call each, and two runs of the same media in one call are bit-equal (steps 1 and 5), so any
  //    difference is the media's. The size is printed, not held: these random rows move the row about as much as a
  //    cut does (Qwen4-35B-A3B one card, 8 tokens after the image: 0.0103 and 0.0155 against a cut's 0.0058)
  say(!same_bits(rows_only.logits, img.logits), "controls: the rows at identity positions differ",
      distance(rows_only.logits, img.logits), false);
  say(!same_bits(pos_only.logits, img.logits), "controls: the positions without the rows differ",
      distance(pos_only.logits, img.logits), false);
  // 5. nothing held over
  same(run(e, imm, nullptr, tp, {}, used), plain, "text after set_media(null) == the first text run");
  if (one_card) {
    if (one_card->img.logits.empty()) {
      *one_card = {img, flat};
    } else {
      const double d = distance(img.logits, one_card->img.logits);
      const double dt = distance(flat.logits, one_card->flat.logits);
      say(d <= std::max(kTol, kNoise * dt) && (img.ids == one_card->img.ids || flat.ids != one_card->flat.ids),
          "image run vs the one-card run (as text " + g3(dt) + ")", d,
          same_bits(img.logits, one_card->img.logits));
    }
  }
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  std::string ckpt;
  try {
    ckpt = loader::resolve_snapshot(argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ");
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  std::vector<std::string> modes;
  bool mtp = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "one" || a == "tp")
      modes.push_back(a);
    else if (a == "--mtp")
      mtp = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  uint32_t gpus = 0;
  try {
    gpus = l0::Context::gpu_count();
  } catch (const std::exception&) {   // no Level Zero driver at all
  }
  if (gpus < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  l0::Context d0(0u);
  std::unique_ptr<l0::Context> d1;
  if (gpus >= 2) d1 = std::make_unique<l0::Context>(d0, 1u);
  const bool peers = d1 && d0.can_access_peer(*d1) && d1->can_access_peer(d0);
  if (modes.empty()) modes = peers ? std::vector<std::string>{"one", "tp"} : std::vector<std::string>{"one"};
  const Ids src = golden::read_ids("tests/golden/prompts/long.ids");   // 2,820 ids; the image prompt takes 400
  CHECK(src.size() >= 400);
  bool ok = true;
  OneCard one_card;
  for (const std::string& mode : modes) {
    if (mode != "one" && !peers) {
      std::printf("SKIP %s: two cards with peer access needed\n", mode.c_str());
      continue;
    }
    l0::CmdList imm = l0::CmdList::immediate(d0);
    if (mode == "tp") {
      if (mtp) std::printf("note: tp loads the head per card\n");
      const auto load = [&](bool tower) {
        std::array<loader::LoadedModel, 2> cards{
            loader::load_tp(d0, ckpt, {0, runtime::kTpDefaultCrossing}, kMaxLen, kHead, mtp),
            loader::load_tp(*d1, ckpt, {1, runtime::kTpDefaultCrossing}, kMaxLen, kHead, mtp)};
        for (loader::LoadedModel& c : cards) c.mrope = tower;
        return cards;
      };
      Row off;
      {
        std::array<loader::LoadedModel, 2> cards = load(false);
        const uint32_t used = cards[0].desc->vocab_used;
        runtime::TpEngine e(d0, *d1, std::move(cards), kMaxLen, {}, runtime::default_kv_cache());
        e.prepare_prefill();
        off = text_off("tp", e, imm, src, used, ok);
      }
      std::array<loader::LoadedModel, 2> cards = load(true);
      const uint32_t hidden = cards[0].desc->hidden, used = cards[0].desc->vocab_used;
      std::printf("qwen media: tp, %s, max_len %u\n", cards[0].desc->name.c_str(), kMaxLen);
      runtime::TpEngine e(d0, *d1, std::move(cards), kMaxLen, {}, runtime::default_kv_cache());
      e.prepare_prefill();
      ok = check_mode("tp", e, imm, src, hidden, used, off, &one_card) && ok;
    } else {
      Row off;
      {
        loader::LoadedModel plain = loader::load(d0, ckpt, kMaxLen, mtp, kHead);
        const uint32_t used = plain.desc->vocab_used;
        runtime::Engine e(d0, std::move(plain), kMaxLen, /*debug_resid=*/false, runtime::default_kv_cache());
        e.prepare_prefill();
        off = text_off("one", e, imm, src, used, ok);
      }
      loader::LoadedModel full = loader::load(d0, ckpt, kMaxLen, mtp, kHead);
      full.mrope = true;
      const uint32_t hidden = full.desc->hidden, used = full.desc->vocab_used;
      std::printf("qwen media: one card, %s, max_len %u\n", full.desc->name.c_str(), kMaxLen);
      runtime::Engine e(d0, std::move(full), kMaxLen, /*debug_resid=*/false, runtime::default_kv_cache());
      e.prepare_prefill();
      ok = check_mode("one", e, imm, src, hidden, used, off, &one_card) && ok;
    }
  }
  std::printf("qwen_media_test %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
