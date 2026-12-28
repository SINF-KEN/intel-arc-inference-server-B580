// Qwen4-35B-A3B's image requests in the engine against the CPU reference: tools/oracle/qwen4exp_ref.py `image` ran each
// case's chat request (one image, then the question; thinking off) through transformers in bf16 and in fp32 on the
// same export, and wrote <case>.bf16.json / <case>.fp32.json: the expanded prompt ids, the M-RoPE positions [3][T] and
// the rope delta transformers computes, the image's patch grid, and the greedy ids with each step's top 5 logits.
//   qwen4exp_image_oracle_test <checkpoint> <oracle dir> [one|tp ...] [kv8] [l0-int8] [features:<dir>] [case ...]
// The cases (default: wide, long) are the directory's: wide a 1280 x 610 chart (760 image tokens), long a 1280 x 1908
// painting (2,400: the prompt passes the indexer's 2,048-token budget, so the QSA selection runs on image keys). Per
// case, with the engine's own path from the image file on:
//   1. the processor (vision::preprocess at b70-serve's default pixel limits) gives the oracle's grid; the tower on
//      card 0 encodes it; server::expand_images, from the prompt with one pad, gives the oracle's ids, positions
//      (t, h, w) and delta exactly
//   2. the judge: the fp32 run with the engine's int8 hyper-connection mixers and this mode's head (<case>.fp32hc8head
//      bf16 / int8.json: qwen4exp_ref.py image --hc int8 [--lm-head int8]; the plain fp32 run where the set lacks it).
//      The prompt prefilled (positions and rows from the media), then each of the judge's ids prefilled after it while
//      the bf16, fp32 and judge runs agree: over the ids in all three runs' top 5, the most our logit sits from the
//      judge's is at most kOracle x the most the bf16 run's sits from the fp32 run's, plus kSlack (ours is at
//      up to 4.0 x on Qwen4-35B-A3B, 2.25 logits against 0.56, tp with the int8 cache and pass). The engine sits that
//      far from the judge on the image's own tokens too (fp32 features in place of the tower's: no closer), so a bar
//      this wide cannot see swapped h and w axes in the kernels (qwen4exp_kv8_test's _MR writers hold mrope.h's axes
//      bit for bit); step 1 holds expand_images' axes exactly
//   3. greedy decode lists after the prompt give the judge's or the bf16 run's ids, up to that run's first step whose
//      margin is under twice step 0's bar (two logits each up to the bar off may swap)
//   4. the prompt cut at a position that is not a multiple of 4 inside the image (long: past the indexer's budget,
//      so the indexer's group before the cut is roped from the lead rows), against the one-call prefill: cosine
//      distance at most kTol or kNoise x the same cut of the same ids read as text, as qwen4exp_media_test holds its
//      cuts
// Mode, KV form and pass as qwen4exp_media_test's flags (one card, tp; kv8, l0-int8). The lm_head is the checkpoint's
// bf16 one on one card (tp splits the int8 one). `features:<dir>` takes the reference tower's fp32 features
// (qwen4_vision_ref.py --image's out.f32) in place of the card's, to tell the tower's error from the text model's.
// SKIP 77 without the export, a card (two for tp) or the oracle directory.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "cli/qwen4exp_decode.h"
#include "common/json.h"
#include "runtime/prompt_media.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"
#include "runtime/vision/vision_tower.h"
#include "server/images.h"
#include "vision/image.h"

namespace {
namespace fs = std::filesystem;
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kMinPixels = 65536, kMaxPixels = 4194304;   // b70-serve's defaults, the oracle's
constexpr double kOracle = 4.0;    // our logits from the judge's, against the bf16 run's from the fp32 run's
constexpr double kSlack = 0.25;    // logits
constexpr double kTol = 5e-3;      // cosine distance between two chunkings of one prompt
constexpr double kNoise = 2.0;     // or this many times the same cut of the same ids read as text

struct Step {
  uint32_t token = 0;
  double margin = 0;
  std::vector<std::pair<uint32_t, double>> top5;
};
struct OracleRun {
  Ids ids;
  std::vector<std::array<uint32_t, 3>> pos;
  int32_t delta = 0;
  std::array<uint32_t, 3> grid{};
  std::string image;
  std::vector<Step> steps;
};

OracleRun read_oracle(const fs::path& p) {
  std::ifstream f(p);
  CHECK(f.good());
  const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  const common::json::Value v = common::json::parse(text);
  OracleRun r;
  for (const common::json::Value& x : v.at("ids").arr()) r.ids.push_back(uint32_t(x.num()));
  const auto& axes = v.at("positions").arr();
  CHECK_EQ(axes.size(), size_t(3));
  r.pos.resize(r.ids.size());
  for (size_t a = 0; a < 3; ++a) {
    CHECK_EQ(axes[a].arr().size(), r.ids.size());
    for (size_t t = 0; t < r.ids.size(); ++t) r.pos[t][a] = uint32_t(axes[a].arr()[t].num());
  }
  r.delta = int32_t(v.at("rope_delta").num());
  const auto& grids = v.at("grids").arr();
  CHECK_EQ(grids.size(), size_t(1));
  for (size_t a = 0; a < 3; ++a) r.grid[a] = uint32_t(grids[0].arr()[a].num());
  r.image = (p.parent_path() / fs::path(v.at("images").arr()[0].str()).filename()).string();
  for (const common::json::Value& s : v.at("steps").arr()) {
    Step st;
    st.token = uint32_t(s.at("token").num());
    st.margin = s.at("margin").num();
    for (const common::json::Value& t : s.at("top5").arr())
      st.top5.push_back({uint32_t(t.at("id").num()), t.at("logit").num()});
    r.steps.push_back(st);
  }
  return r;
}

double distance(const std::vector<float>& a, const std::vector<float>& b, uint32_t used) {
  double dot = 0, na = 0, nb = 0;
  for (uint32_t v = 0; v < used; ++v) {
    dot += double(a[v]) * b[v];
    na += double(a[v]) * a[v];
    nb += double(b[v]) * b[v];
  }
  return 1 - dot / std::sqrt(na * nb);
}

// One case through the engine's path: its media from the image file, checked against the oracle's (1)
struct Prepared {
  server::ImagePrompt prompt;
  uint32_t first_pad = 0, pads = 0;
};
Prepared prepare(const OracleRun& o, const std::string& snap, runtime::vision::VisionTower& tower,
                 const runtime::vision::VisionDesc& vd, uint32_t pad, const std::string& features_dir, bool& ok) {
  std::ifstream f(o.image, std::ios::binary);
  CHECK(f.good());
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  vision::ProcessorConfig cfg = vision::processor_config(snap);
  cfg.min_pixels = kMinPixels;
  cfg.max_pixels = std::min(cfg.max_pixels, kMaxPixels);
  vision::Patches p = vision::preprocess(vision::decode_image(bytes), cfg);
  const bool grid = std::array<uint32_t, 3>{p.grid_t, p.grid_h, p.grid_w} == o.grid;
  std::printf("  the processor's grid %u x %u x %u (the oracle's %u x %u x %u)  %s\n", p.grid_t, p.grid_h, p.grid_w,
              o.grid[0], o.grid[1], o.grid[2], grid ? "ok" : "FAIL");
  ok = ok && grid;
  server::VisionIface::Image im{p.grid_t, p.grid_h, p.grid_w, p.digest, nullptr};
  auto features = std::make_shared<std::vector<uint16_t>>(size_t(p.tokens(cfg.merge)) * vd.out_hidden);
  if (features_dir.empty()) {
    tower.encode(p.bf16.data(), p.grid_t, p.grid_h, p.grid_w, features->data());
  } else {   // the reference tower's fp32 features (qwen4_vision_ref.py --image), rounded to bf16 as ours are
    const fs::path f32 = fs::path(features_dir) / fs::path(o.image).stem() / "out.f32";
    std::ifstream in(f32, std::ios::binary);
    CHECK(in.good());
    std::vector<float> v(features->size());
    in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
    CHECK(size_t(in.gcount()) == v.size() * 4);
    for (size_t i = 0; i < v.size(); ++i) {
      uint32_t b;
      std::memcpy(&b, &v[i], 4);
      (*features)[i] = uint16_t((b + 0x7fff + ((b >> 16) & 1)) >> 16);
    }
    std::printf("  the features: the reference tower's (%s)\n", f32.c_str());
  }
  im.features = features;
  Prepared r;
  Ids one;   // the prompt as the chat format writes it: one pad for the image
  for (const uint32_t id : o.ids) {
    if (id == pad && r.pads++ == 0) r.first_pad = uint32_t(one.size());
    if (id != pad || r.pads == 1) one.push_back(id);
  }
  r.prompt = server::expand_images(one, {im}, pad, cfg.merge);
  const bool ids = r.prompt.ids == o.ids, pos = r.prompt.media->pos == o.pos, shift = r.prompt.media->shift == o.delta;
  std::printf("  expand_images: %zu ids, positions and delta %d against the oracle's  %s\n", r.prompt.ids.size(),
              r.prompt.media->shift, ids && pos && shift ? "ok" : "FAIL");
  if (!pos)
    for (size_t t = 0; t < std::min(o.pos.size(), r.prompt.media->pos.size()); ++t)
      if (r.prompt.media->pos[t] != o.pos[t]) {
        std::printf("    token %zu: ours (%u, %u, %u), the oracle's (%u, %u, %u)\n", t, r.prompt.media->pos[t][0],
                    r.prompt.media->pos[t][1], r.prompt.media->pos[t][2], o.pos[t][0], o.pos[t][1], o.pos[t][2]);
        break;
      }
  ok = ok && ids && pos && shift;
  return r;
}

template <class E>
bool check_case(const char* mode, E& e, const std::string& name, const OracleRun& bf, const OracleRun& f32,
                const OracleRun& judge, const Prepared& pr, uint32_t used) {
  bool ok = true;
  const std::shared_ptr<const runtime::PromptMedia> media = pr.prompt.media;
  const Ids& ids = pr.prompt.ids;
  // 2. teacher-forced on the judge's ids while the three runs agree: each step's row against the judge's
  const size_t steps = std::min({bf.steps.size(), f32.steps.size(), judge.steps.size()});
  size_t forced = 0;   // the steps the three runs agree on (the first included)
  while (forced < steps && (forced == 0 || (bf.steps[forced - 1].token == judge.steps[forced - 1].token &&
                                            f32.steps[forced - 1].token == judge.steps[forced - 1].token)))
    ++forced;
  std::vector<std::vector<float>> rows;
  e.set_media(media);
  e.reset();
  e.prefill(ids);
  for (size_t j = 0; j < forced; ++j) {
    if (j) e.prefill({judge.steps[j - 1].token});
    rows.push_back(e.read_logits());
  }
  double worst = -1e30, bar0 = 0;   // the most a step's ours exceeds its bar by (negative: within); step 0's bar
  for (size_t j = 0; j < forced; ++j) {
    double ours = 0, ref = 0;
    uint32_t common = 0;
    for (const auto& [id, lj] : judge.steps[j].top5)
      for (const auto& [ib, lb] : bf.steps[j].top5)
        for (const auto& [i32, l32] : f32.steps[j].top5)
          if (id == ib && id == i32) {
            ours = std::max(ours, std::fabs(rows[j][id] - lj));
            ref = std::max(ref, std::fabs(lb - l32));
            ++common;
          }
    const double bar = kOracle * ref + kSlack;
    if (j == 0) bar0 = bar;
    const bool good = common > 0 && ours <= bar;
    if (j == 0 || !good)
      std::printf("  %-4s %-5s step %zu: ours from the judge %.4f, bf16 from fp32 %.4f over %u ids (bar %.4f)  %s\n",
                  mode, name.c_str(), j, ours, ref, common, bar, good ? "ok" : "FAIL");
    if (!good)
      for (const auto& [id, lj] : judge.steps[j].top5)
        std::printf("    id %u: ours %.3f, the judge %.3f\n", id, rows[j][id], lj);
    worst = std::max(worst, ours - bar);
    ok = ok && good;
  }
  std::printf("  %-4s %-5s %zu teacher-forced steps: the closest any came to its bar %.4f\n", mode, name.c_str(),
              forced, -worst);
  // 3. greedy decode lists after the prompt: the judge's or the bf16 run's ids, each up to its first step whose margin
  //    is under twice step 0's bar (two logits each up to the bar off can swap)
  e.set_media(media);
  e.reset();
  e.prefill(ids);
  const Ids got = e.generate(uint32_t(judge.steps.size()));
  bool greedy = false;
  for (const OracleRun* o : {&judge, &bf}) {
    size_t same = 0;
    while (same < got.size() && same < o->steps.size() && got[same] == o->steps[same].token) ++same;
    const bool tie = same < got.size() && same < o->steps.size() && o->steps[same].margin < 2 * bar0;
    std::printf("  %-4s %-5s greedy: %zu of %zu ids the %s run's", mode, name.c_str(), same, got.size(),
                o == &bf ? "bf16" : "judge");
    if (same < got.size() && same < o->steps.size())
      std::printf(" (then its margin %.3f: %s)", o->steps[same].margin, tie ? "a near tie" : "not a tie");
    std::printf("\n");
    greedy = greedy || same == got.size() || tie;
  }
  std::printf("  %-4s %-5s greedy  %s\n", mode, name.c_str(), greedy ? "ok" : "FAIL");
  ok = ok && greedy;
  // 4. a cut that is not a multiple of 4 inside the image, against the one-call prefill; the bar as
  //    qwen4exp_media_test's: kTol, or kNoise x the same cut of the same ids read as text
  const uint32_t at = pr.first_pad + std::min(pr.pads - 4, 2200u);
  const uint32_t cut = at - at % 4 + 2;
  CHECK(cut % 4 != 0 && cut > pr.first_pad && cut < pr.first_pad + pr.pads);
  const auto cut_distance = [&](const std::shared_ptr<const runtime::PromptMedia>& m) {
    e.set_media(m);
    e.reset();
    e.prefill(ids);
    std::vector<float> one = e.read_logits();
    e.set_media(m);
    e.reset();
    e.prefill(Ids(ids.begin(), ids.begin() + cut));
    e.prefill(Ids(ids.begin() + cut, ids.end()));
    return distance(e.read_logits(), one, used);
  };
  const double d = cut_distance(media), dt = cut_distance(nullptr);
  const bool cut_ok = d <= std::max(kTol, kNoise * dt);
  std::printf("  %-4s %-5s cut at %u (inside the image) vs one call: distance %.3g (as text %.3g)  %s\n", mode,
              name.c_str(), cut, d, dt, cut_ok ? "ok" : "FAIL");
  return ok && cut_ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <checkpoint> <oracle dir> [one|tp ...] [kv8] [l0-int8] [features:<dir>] [case ...]\n",
                 argv[0]);
    return 2;
  }
  namespace cq = cli::qwen4exp;
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  if (cq::model_name(snap) != "Qwen4-35B-A3B") {
    std::printf("SKIP: %s is not Qwen4-35B-A3B\n", snap.c_str());
    return 77;
  }
  const fs::path dir = argv[2];
  std::vector<std::string> modes, cases;
  bool kv8 = false, pf_int8 = false;
  std::string features_dir;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "one" || a == "tp") modes.push_back(a);
    else if (a == "kv8") kv8 = true;
    else if (a == "l0-int8") pf_int8 = true;
    else if (a.rfind("features:", 0) == 0) features_dir = a.substr(9);
    else cases.push_back(a);
  }
  if (cases.empty()) cases = {"wide", "long"};
  for (const std::string& c : cases)
    if (!fs::exists(dir / (c + ".bf16.json")) || !fs::exists(dir / (c + ".fp32.json"))) {
      std::printf("SKIP: no oracle case %s under %s (tools/oracle/qwen4exp_ref.py image writes it)\n", c.c_str(),
                  dir.c_str());
      return 77;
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
  if (modes.empty()) modes = gpus >= 2 ? std::vector<std::string>{"one", "tp"} : std::vector<std::string>{"one"};
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(snap, false, false);
  const uint32_t pad = uint32_t(loader::read_json(snap + "config.json").at("image_token_id").num());
  const runtime::vision::VisionDesc vd = runtime::vision::vision_desc(snap);
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  bool ok = true;
  for (const std::string& mode : modes) {
    if (mode == "tp" && gpus < 2) {
      std::printf("SKIP tp: one GPU\n");
      continue;
    }
    cq::DecodeArgs a;
    a.path = snap;
    a.lm_head = mode == "one" ? loader::LmHeadForm::Checkpoint : loader::LmHeadForm::Int8;   // tp splits the int8 one
    a.prefill = true;
    a.kv8 = kv8;
    a.pp_backend = pf_int8 ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0;
    a.max_len = cli::MaxLenArg{false, 16384};
    a.pipe.mode = mode == "one" ? cli::Parallel::One : cli::Parallel::Tp;
    a.cards = mode == "one" ? 1 : 2;
    auto c0 = std::make_unique<l0::Context>(0u);
    std::unique_ptr<l0::Context> c1 = a.cards == 2 ? std::make_unique<l0::Context>(*c0, 1u) : nullptr;
    std::vector<l0::Context*> ctx = {c0.get()};
    if (c1) ctx.push_back(c1.get());
    runtime::vision::VisionTower tower(*c0, snap, vd, kMaxPixels / (vd.patch * vd.patch));
    a.vision_bytes = tower.device_bytes();
    const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), c1 ? c1->memory_bytes() : c0->memory_bytes()};
    const cq::Settled s = cq::settle(full, a, dev, snap, &ple);
    loader::Q4LoadedModel m = loader::load_qwen4exp(ctx, snap, s.max_len, s.placement, a.lm_head, 0, false,
                                                    s.tier ? &*s.tier : nullptr, s.tier1 ? &*s.tier1 : nullptr,
                                                    s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8());
    m.desc.seqs = s.desc.seqs;
    m.desc.mrope = true;
    const uint32_t used = m.desc.vocab_used;
    std::printf("%s%s%s:\n", mode.c_str(), kv8 ? ", kv int8" : "", pf_int8 ? ", l0-int8" : "");
    const auto each = [&](auto& e) {
      e.prepare_prefill();
      for (const std::string& c : cases) {
        const OracleRun bf = read_oracle(dir / (c + ".bf16.json")), f32 = read_oracle(dir / (c + ".fp32.json"));
        // the judge: fp32 with the engine's int8 hyper-connections and this mode's head, where the set has it
        const fs::path jp = dir / (c + (mode == "one" ? ".fp32hc8headbf16.json" : ".fp32hc8headint8.json"));
        const OracleRun judge = fs::exists(jp) ? read_oracle(jp) : f32;
        std::printf("  the judge: %s\n", fs::exists(jp) ? jp.filename().c_str() : "the fp32 run (no int8-mixer run)");
        std::printf(" %s: %zu ids, image grid %u x %u x %u\n", c.c_str(), bf.ids.size(), bf.grid[0], bf.grid[1],
                    bf.grid[2]);
        CHECK(bf.ids == f32.ids && bf.pos == f32.pos);
        const Prepared pr = prepare(bf, snap, tower, vd, pad, features_dir, ok);
        ok = check_case(mode.c_str(), e, c, bf, f32, judge, pr, used) && ok;
      }
    };
    if (mode == "tp") {
      rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(m), s.max_len);
      each(e);
    } else {
      rq::Qwen4ExpEngine e(*c0, std::move(m), s.max_len);
      each(e);
    }
  }
  std::printf("qwen4exp_image_oracle_test %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
