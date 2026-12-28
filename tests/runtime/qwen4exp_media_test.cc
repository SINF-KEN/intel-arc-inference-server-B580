// Qwen4-35B-A3B's and Qwen3.8-Flash-Next's images in the engine: a request's M-RoPE positions and injected embedding
// rows (runtime::PromptMedia) through the prompt pass and the decode list, on one card and tp.
//   qwen4exp_media_test <checkpoint> <prompt.ids> [one|tp ...] [kv8] [l0-int8] [--cache <weights-cache-dir>]
//                       [--layers N]
// The real checkpoint, planned and loaded as b70-serve does (cli::qwen4exp::settle, max_len 16384); each mode named
// (default: one, then tp when a second card is present) gets its own engine in turn; `kv8` runs the int8 KV
// cache (the _KV8 twins), `l0-int8` the int8 prompt pass (the _I8S writers). Flash-Next's whole model does not fit one
// card: its default mode is tp, and `one` needs --layers N. SKIP 77 without the checkpoint or a card. What it
// checks, per mode (a text prompt, then the prompt with 64 image pad ids at 200):
//   0. an engine loaded without the vision tower (Qwen4ExpDesc::mrope off: the plain builds, what b70-serve binds
//      without --vision) refuses images; its text run is kept, and the engine is dropped before the next load
//   1. text, on the engine loaded with the tower (the _MR builds): set_media(null), media with every position equal to
//      the index, and step 0's run give the same logits row and ids bit for bit (the _MR kernels at identity positions
//      are the plain kernels' bits)
//   2. image: the media's rows over the pads and 3D positions (an 8 x 8 merged grid at 200, the text after it at 208 + i):
//      the prompt cut at a block end inside the image (232), before it (200) and after it (264), through two prefill
//      calls (the second starts at the cut: a prefix-cache restore leaves base anywhere), against the one-call prefill:
//      the logits' cosine distance and the first ids; bitwise where the chunks fall in the same GEMM classes (printed).
//      The rows alone and the 3D positions alone are cut at 232 too, printed to name the part a failed cut is. And one
//      call in chunks of 24 rows (an image larger than a chunk: its rows staged into three), held the same way, and on
//      one card the first QSA layer's keys over the image's tokens against the one call's (the same bar).
//   3. decode: the first ids after the prompt (decode lists at p + shift) against the prompt + those ids prefilled in
//      one call (positions p + shift from the media's shift): the next id and the logits' distance
//      Both distances are held to kTol, or to kNoise x the same check on the same ids read as text (no media) where
//      that is larger: the bar is what chunking and decode cost this model without images (decode's also takes
//      the mode's largest text cut: one text decode is a loose sample on the int8 cache). The ids are held too,
//      unless the text run's own ids moved under the same cut (a near tie, as the int8 cache and --layers make); a
//      decoded id also stands when the prefilled row picks another by less than kNoise x the most a logit moves between
//      the text twin's decode and prefill rows (a near tie the text did not happen to land on).
//   4. the media is used: the same rows with identity positions, and the 3D positions without the rows, are not
//      the image run's row bit for bit (one call each; the distances printed)
//   5. a request after set_media(null) and reset() gives step 1's text row bit for bit (nothing is held over)
// Across modes the one-card image run's row is the bar for tp: kTol, or kNoise x the two modes' text runs apart.
// kTol: the image cuts are 0.0018 to 0.0033 apart on Qwen4-35B-A3B's 40 layers (bf16, one card and tp).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/qwen4exp_decode.h"
#include "runtime/prompt_media.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"

namespace {
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kPad = 248056;        // <|image_pad|>
constexpr uint32_t kImageAt = 200, kGrid = 8, kPads = kGrid * kGrid;   // an 8 x 8 merged grid
constexpr uint32_t kGen = 8;
constexpr double kTol = 5e-3;            // cosine distance between two chunkings of one prompt (and of two modes)
constexpr double kNoise = 2.0;           // or this many times the same check on the same ids read as text

double distance(const std::vector<float>& a, const std::vector<float>& b, uint32_t used) {
  double dot = 0, na = 0, nb = 0;
  for (uint32_t v = 0; v < used; ++v) {
    dot += double(a[v]) * b[v];
    na += double(a[v]) * a[v];
    nb += double(b[v]) * b[v];
  }
  return 1 - dot / std::sqrt(na * nb);
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b, uint32_t used) {
  return std::memcmp(a.data(), b.data(), size_t(used) * 4) == 0;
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

template <class E>
Row run(E& e, const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids, const std::vector<uint32_t>& cuts,
        uint32_t used, uint32_t chunk = 0) {
  e.set_media(media);
  e.reset();
  uint32_t from = 0;
  for (const uint32_t cut : cuts) {
    e.prefill(Ids(ids.begin() + from, ids.begin() + cut), chunk);
    from = cut;
  }
  e.prefill(Ids(ids.begin() + from, ids.end()), chunk);
  Row r;
  r.logits = e.read_logits();
  r.logits.resize(used);
  r.ids = e.generate(kGen);
  return r;
}

// 0. the text run of an engine loaded without the vision tower, which refuses images
template <class E>
Row text_off(const char* mode, E& e, const Ids& text, uint32_t used, bool& ok) {
  bool refused = false;
  try {
    e.set_media(std::make_shared<runtime::PromptMedia>());
  } catch (const std::logic_error&) {
    refused = true;
  }
  std::printf("  %-4s %-58s %s\n", mode, "vision off: set_media refuses images", refused ? "ok" : "FAIL");
  ok = ok && refused;
  return run(e, nullptr, Ids(text.begin(), text.begin() + 400), {}, used);
}

template <class E>
bool check_mode(const char* mode, E& e, const Ids& text, uint32_t hidden, uint32_t used, const Row& off,
                OneCard* one_card) {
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
    const bool bits = same_bits(a.logits, b.logits, used), ids = a.ids == b.ids;
    say(bits && ids, ids ? what : what + " (the ids differ)", distance(a.logits, b.logits, used), bits);
  };
  const auto first4 = [](const Ids& a, const Ids& b) { return std::equal(a.begin(), a.begin() + 4, b.begin()); };
  // 1. text
  const Ids tp(text.begin(), text.begin() + 400);
  const Row plain = run(e, nullptr, tp, {}, used);
  auto identity = std::make_shared<runtime::PromptMedia>();
  for (uint32_t t = 0; t < tp.size(); ++t) identity->pos.push_back({t, t, t});
  same(plain, run(e, identity, tp, {}, used), "text: identity media == no media");
  same(off, plain, "text: vision off (plain builds) == vision on, no media");
  // 2. image, then the rows alone and the positions alone cut inside it; `flat`: the same ids read as text, the bar's
  const ImagePrompt ip = image_prompt(text, hidden);
  const Row img = run(e, ip.media, ip.ids, {}, used);
  const Row flat = run(e, nullptr, ip.ids, {}, used);
  const Row rows_only = run(e, ip.only_rows, ip.ids, {}, used), pos_only = run(e, ip.only_pos, ip.ids, {}, used);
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
    const Row r = run(e, *c.media, ip.ids, {c.at}, used), t = run(e, nullptr, ip.ids, {c.at}, used);
    const double d = distance(r.logits, c.whole->logits, used), dt = distance(t.logits, flat.logits, used);
    text_cuts = std::max(text_cuts, dt);
    const std::string what =
        std::string(c.what) + ": cut at " + std::to_string(c.at) + " vs one call (as text " + g3(dt) + ")";
    if (c.whole != &img) {   // a part alone: names the part when an image cut fails
      note(what, d);
      continue;
    }
    // the first ids too, unless the text run's moved under the same cut (a near tie: the ids are noise there)
    say(d <= std::max(kTol, kNoise * dt) && (first4(r.ids, img.ids) || !first4(t.ids, flat.ids)), what, d,
        same_bits(r.logits, img.logits, used));
  }
  // 2b. one call in chunks of 24 rows: the image's 64 tokens over three chunks, two of them starting inside it
  {
    const Row r = run(e, ip.media, ip.ids, {}, used, 24), t = run(e, nullptr, ip.ids, {}, used, 24);
    const double d = distance(r.logits, img.logits, used), dt = distance(t.logits, flat.logits, used);
    text_cuts = std::max(text_cuts, dt);
    say(d <= std::max(kTol, kNoise * dt) && (first4(r.ids, img.ids) || !first4(t.ids, flat.ids)),
        "image: 24-row chunks vs one call (as text " + g3(dt) + ")", d, same_bits(r.logits, img.logits, used));
    // one card: the first QSA layer's keys over the image's tokens - the last row is too far past the image to see
    // a chunk that stages the wrong rows; the keys of those tokens are not
    if constexpr (std::is_same_v<E, rq::Qwen4ExpEngine>) {
      uint32_t L = 0;
      while (!e.model().desc.is_qsa(L)) ++L;
      const bool kv8 = e.model().desc.kv8;
      const auto keys = [&](const std::shared_ptr<const runtime::PromptMedia>& m, uint32_t chunk) {
        run(e, m, ip.ids, {}, used, chunk);
        const std::vector<uint16_t> w = e.read_kv(L, kImageAt, kPads, false);
        std::vector<float> f;
        for (const uint16_t x : w) {
          if (kv8) {   // two int8 codes a word
            f.push_back(float(int8_t(x & 0xFF)));
            f.push_back(float(int8_t(x >> 8)));
          } else {
            const uint32_t u = uint32_t(x) << 16;
            float v;
            std::memcpy(&v, &u, 4);
            f.push_back(v);
          }
        }
        return f;
      };
      const std::vector<float> whole = keys(ip.media, 0), part = keys(ip.media, 24);
      const std::vector<float> twhole = keys(nullptr, 0), tpart = keys(nullptr, 24);
      const double dk = distance(part, whole, uint32_t(whole.size())),
                   dkt = distance(tpart, twhole, uint32_t(twhole.size()));
      say(dk <= std::max(kTol, kNoise * dkt),
          "image: 24-row chunks, layer " + std::to_string(L) + "'s keys over the image (as text " + g3(dkt) + ")", dk,
          part == whole);
    }
  }
  // 3. decode lists at p + shift against the prompt prefilled with those ids
  {
    // the row after three decode steps (the one that decided ids[3]) against the prompt + ids[0..2] prefilled: the
    // prompt alone first, since run() also steps kGen ids and two generate() calls are one stream
    struct Decode3 {
      double distance;
      bool next;      // the prefilled row's id is the decoded one
      float margin;   // the prefilled row's logit of its id over the decoded one's
      float moved;    // the largest logit difference between the two rows
    };
    const auto decode3 = [&](const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids) {
      e.set_media(media);
      e.reset();
      e.prefill(ip.ids);
      e.generate(3);
      std::vector<float> after3 = e.read_logits();
      after3.resize(used);
      Ids longer = ip.ids;
      longer.insert(longer.end(), ids.begin(), ids.begin() + 3);
      const Row l = run(e, media, longer, {}, used);
      // the prefilled row's margin of its own id over the decoded one, and the largest logit the two rows move
      float moved = 0;
      for (size_t i = 0; i < used; ++i) moved = std::max(moved, std::fabs(l.logits[i] - after3[i]));
      return Decode3{distance(l.logits, after3, used), l.ids[0] == ids[3], l.logits[l.ids[0]] - l.logits[ids[3]],
                     moved};
    };
    const Decode3 im = decode3(ip.media, img.ids), tx = decode3(nullptr, flat.ids);
    const double d = im.distance, dt = tx.distance;
    // the text twin is one sample of decode against prefill, and on the int8 cache it is a loose one (0.043 one
    // card, 0.119 tp, the same prompt on Qwen4-35B-A3B): the bar takes the mode's text cuts too. A moved id is a near
    // tie when the prefilled row picks its id by less than kNoise x the most a logit moves between the text twin's two
    // rows (Flash-Next, 18 layers, int8 cache and pass, one card: a 0.048 pick against the text twin's 0.47)
    const bool tie = im.margin <= kNoise * tx.moved;
    if (!im.next) std::printf("    the next id moved: the prefilled row picks its own by %.4f, text moves a logit by up "
                              "to %.4f\n", im.margin, tx.moved);
    say(d <= std::max(kTol, kNoise * std::max(dt, text_cuts)) && (im.next || !tx.next || tie),
        "decode: 3 steps at p + shift vs the prompt + 3 ids prefilled (as text " + g3(dt) + ")", d, false);
  }
  // 4. the media is used: the rows at identity positions and the 3D positions without the rows each change the image
  //    run's row. One call each, and two runs of the same media in one call are bit-equal (steps 1 and 5), so any
  //    difference is the media's. The size is printed, not held: these random rows move the row about as much as a
  //    cut does (Qwen4-35B-A3B one card, 8 tokens after the image: 0.0103 and 0.0155 against a cut's 0.0058)
  say(!same_bits(rows_only.logits, img.logits, used), "controls: the rows at identity positions differ",
      distance(rows_only.logits, img.logits, used), false);
  say(!same_bits(pos_only.logits, img.logits, used), "controls: the positions without the rows differ",
      distance(pos_only.logits, img.logits, used), false);
  // 5. nothing held over
  same(run(e, nullptr, tp, {}, used), plain, "text after set_media(null) == the first text run");
  if (one_card) {
    if (one_card->img.logits.empty()) {
      *one_card = {img, flat};
    } else {
      const double d = distance(img.logits, one_card->img.logits, used);
      const double dt = distance(flat.logits, one_card->flat.logits, used);
      say(d <= std::max(kTol, kNoise * dt) && (img.ids == one_card->img.ids || flat.ids != one_card->flat.ids),
          "image run vs the one-card run (as text " + g3(dt) + ")", d,
          same_bits(img.logits, one_card->img.logits, used));
    }
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <checkpoint> <prompt.ids> [one|tp ...] [--cache DIR] [--layers N]\n", argv[0]);
    return 2;
  }
  namespace cq = cli::qwen4exp;
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const std::string name = cq::model_name(snap);
  if (name != "Qwen4-35B-A3B" && name != "Qwen3.8-Flash-Next") {
    std::printf("SKIP: %s is not Qwen4-35B-A3B or Qwen3.8-Flash-Next\n", snap.c_str());
    return 77;
  }
  std::vector<std::string> modes;
  std::string cache;
  uint32_t layers = 0;
  bool kv8 = false, pf_int8 = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "one" || a == "tp") modes.push_back(a);
    else if (a == "kv8") kv8 = true;
    else if (a == "l0-int8") pf_int8 = true;
    else if (a == "--cache" && i + 1 < argc) cache = argv[++i];
    else if (a == "--layers" && i + 1 < argc) layers = uint32_t(std::atoi(argv[++i]));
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
  const bool whole_flash_next = name == "Qwen3.8-Flash-Next" && layers == 0;   // routed experts partly in host memory
  if (modes.empty()) {
    if (gpus >= 2) modes = {"one", "tp"};
    else modes = {"one"};
    if (whole_flash_next) modes.erase(modes.begin());
  }
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(snap, false, false);
  const Ids src = qwen4exp_rig::read_ids(argv[2], full.vocab);
  CHECK(src.size() >= 400);
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  bool ok = true;
  OneCard one_card;
  for (const std::string& mode : modes) {
    if (mode != "one" && gpus < 2) {
      std::printf("SKIP %s: one GPU\n", mode.c_str());
      continue;
    }
    if (mode == "one" && whole_flash_next) {
      std::printf("SKIP one: the whole model does not fit one card; give --layers N\n");
      continue;
    }
    cq::DecodeArgs a;
    a.path = snap;
    a.lm_head = loader::LmHeadForm::Int8;
    a.prefill = true;
    a.layers = layers;
    a.kv8 = kv8;
    a.pp_backend = pf_int8 ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0;
    a.max_len = cli::MaxLenArg{false, 16384};
    if (!cache.empty()) a.weights_cache = cache;
    a.pipe.mode = mode == "one" ? cli::Parallel::One : cli::Parallel::Tp;
    a.cards = mode == "one" ? 1 : 2;
    auto c0 = std::make_unique<l0::Context>(0u);
    std::unique_ptr<l0::Context> c1 = a.cards == 2 ? std::make_unique<l0::Context>(*c0, 1u) : nullptr;
    std::vector<l0::Context*> ctx = {c0.get()};
    if (c1) ctx.push_back(c1.get());
    const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), c1 ? c1->memory_bytes() : c0->memory_bytes()};
    const cq::Settled s = cq::settle(full, a, dev, snap, &ple);
    const auto load = [&](bool tower) {
      loader::Q4LoadedModel m = loader::load_qwen4exp(
          ctx, snap, s.max_len, s.placement, a.lm_head, s.desc.layers == full.layers ? 0 : s.desc.layers, false,
          s.tier ? &*s.tier : nullptr, s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(),
          a.weights_cache);
      m.desc.seqs = s.desc.seqs;
      m.desc.mrope = tower;
      return m;
    };
    Row off;
    {
      loader::Q4LoadedModel plain = load(false);
      const uint32_t used = plain.desc.vocab_used;
      if (mode == "tp") {
        rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(plain), s.max_len);
        e.prepare_prefill();
        off = text_off(mode.c_str(), e, src, used, ok);
      } else {
        rq::Qwen4ExpEngine e(*c0, std::move(plain), s.max_len);
        e.prepare_prefill();
        off = text_off(mode.c_str(), e, src, used, ok);
      }
    }
    loader::Q4LoadedModel model = load(true);
    const uint32_t hidden = model.desc.hidden, used = model.desc.vocab_used;
    std::printf("qwen4exp media: %s %s, max_len %u, %u layers%s%s\n", name.c_str(), mode.c_str(), s.max_len,
                s.desc.layers, kv8 ? ", kv int8" : "", pf_int8 ? ", l0-int8" : "");
    if (mode == "tp") {
      rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len);
      e.prepare_prefill();
      ok = check_mode(mode.c_str(), e, src, hidden, used, off, &one_card) && ok;
    } else {
      rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len);
      e.prepare_prefill();
      ok = check_mode(mode.c_str(), e, src, hidden, used, off, &one_card) && ok;
    }
  }
  std::printf("qwen4exp_media_test %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
