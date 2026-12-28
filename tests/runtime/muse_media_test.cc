// muse_media_test - a request's image rows in Muse Glimmer 1.5's prompt pass (runtime::PromptMedia on
// runtime::muse::MuseEngine and MuseTpEngine), with no vision tower: the rows given are the model's own.
//
//   muse_media_test <snapshot> [<DFlash 2 drafter snapshot>] [--tp] [--l0-int8]
//
// A text prompt of 2,400 ids. Three runs of its positions, [1000, 1100), [1500, 1540) and [2100, 2140), stand for three
// pictures: their ids become the image token and the media rows are those tokens' own normed embedding rows (the
// embedding tap of a decode step). The prompt pass must then compute what the text prompt computes, bit for bit:
//
//   1. the next id, the last row's logits and every persistent buffer, in chunks of 1,024 rows (the first picture
//      lies across the chunk edge at 1,024; chunks 0 and 2 stage their rows in the same lane on two cards);
//   2. the same ids with no media give other logits (the image token's own row: the check sees rows that are dropped);
//   3. the pass in two calls, the second from position 1,088 inside the first picture (where a prefix cache restore
//      continues), against the text prompt in the same two calls;
//   4. on the second request's slot, and the first slot's text prompt after it (its media let go);
//   5. with the drafter attached, the 15 drafts after the prompt, in each case above.
//
// One card and l0 by default; --tp runs the two-card engine, --l0-int8 the int8 pass. Exit 77 (SKIP) without the
// snapshot, a card, or (--tp) two cards with access to each other.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "runtime/muse/muse_engine.h"
#include "runtime/muse/muse_tp_engine.h"
#include "runtime/prompt_media.h"

namespace {

constexpr uint32_t kPrompt = 2400, kChunk = 1024, kSplit = 1088;
constexpr uint32_t kPictures[3][2] = {{1000, 1100}, {1500, 1540}, {2100, 2140}};   // [first, end)

struct Pass {
  uint32_t next = 0;
  std::vector<float> logits;
  std::vector<uint8_t> state;
  std::vector<uint32_t> drafts;
};

bool same(const Pass& a, const Pass& b, bool state) {
  return a.next == b.next && a.logits.size() == b.logits.size() &&
         std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * 4) == 0 && a.drafts == b.drafts &&
         (!state || a.state == b.state);
}

template <class Engine>
bool run(Engine& eng) {
  const model::Muse15Desc& d = eng.desc();
  const uint32_t H = d.hidden, pad = 200092;   // <|patch|>
  CHECK(pad < d.vocab);
  std::vector<uint32_t> text(kPrompt);
  uint32_t x = 0x2468ace1u;
  for (uint32_t& id : text) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    id = 100u + x % (d.vocab - 200u);
    if (id == pad) id = 100;
  }
  // each picture's rows: its tokens' normed embedding rows, the first tap of a decode step
  std::vector<uint32_t> ids = text;
  auto media = std::make_shared<runtime::PromptMedia>();
  eng.select_slot(0);
  for (const auto& p : kPictures) {
    auto rows = std::make_shared<std::vector<uint16_t>>();
    for (uint32_t at = p[0]; at < p[1]; ++at) {
      eng.reset();
      (void)eng.step(text[at], 0);
      const std::vector<uint16_t> taps = eng.taps();
      CHECK(taps.size() >= H);
      rows->insert(rows->end(), taps.begin(), taps.begin() + H);
      ids[at] = pad;
    }
    media->rows.emplace_back(p[0], rows);
  }

  const auto pass = [&](const std::vector<uint32_t>& prompt, std::shared_ptr<const runtime::PromptMedia> m,
                        uint32_t slot, uint32_t split) {
    Pass r;
    eng.select_slot(slot);
    eng.reset();
    eng.set_media(std::move(m));
    if (split != 0) {
      (void)eng.prefill(std::vector<uint32_t>(prompt.begin(), prompt.begin() + split), nullptr, nullptr, kChunk);
      r.next = eng.prefill(std::vector<uint32_t>(prompt.begin() + split, prompt.end()), nullptr, nullptr, kChunk);
    } else {
      r.next = eng.prefill(prompt, nullptr, nullptr, kChunk);
    }
    r.logits = eng.logits();
    eng.read_persistent_state(r.state);
    if (eng.has_drafter()) {
      const auto& out = eng.propose(r.next, 15);
      r.drafts.assign(out.ids, out.ids + out.k);
    }
    eng.set_media(nullptr);
    return r;
  };

  bool ok = true;
  const auto report = [&](const char* what, bool pass_ok) {
    std::printf("  %-74s %s\n", what, pass_ok ? "ok" : "**DIFFERENT**");
    ok &= pass_ok;
  };
  const Pass plain = pass(text, nullptr, 0, 0);
  report("rows across a chunk edge and in every chunk: the text prompt's bits", same(pass(ids, media, 0, 0), plain, true));
  const Pass dropped = pass(ids, nullptr, 0, 0);
  report("the same ids with no media give other logits",
         std::memcmp(dropped.logits.data(), plain.logits.data(), plain.logits.size() * 4) != 0);
  report("a second call from position 1,088 inside the first picture",
         same(pass(ids, media, 0, kSplit), pass(text, nullptr, 0, kSplit), true));
  if (eng.slots() > 1) {
    report("on the second request's slot", same(pass(ids, media, 1, 0), plain, false));
    report("the first slot's text prompt after it", same(pass(text, nullptr, 0, 0), plain, false));
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !argv[1][0] || !std::filesystem::exists(std::string(argv[1]) + "/config.json")) {
    std::printf("muse_media_test: SKIP (no Muse snapshot)\n");
    return 77;
  }
  const std::string snap = argv[1];
  std::string drafter;
  bool tp = false, w4a8 = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--tp") tp = true;
    else if (a == "--l0-int8") w4a8 = true;
    else if (!a.empty() && std::filesystem::exists(a + "/config.json")) drafter = a;
  }
  uint32_t gpus = 0;
  try {
    gpus = l0::Context::gpu_count();
  } catch (const std::exception&) {   // no Level Zero driver at all
  }
  if (gpus < (tp ? 2u : 1u)) {
    std::printf("muse_media_test: SKIP (%u GPU visible, need %u)\n", gpus, tp ? 2u : 1u);
    return 77;
  }
  std::printf("muse_media_test (%s, %s, %s):\n", tp ? "two cards" : "one card", w4a8 ? "l0-int8" : "l0",
              drafter.empty() ? "no drafter" : "DFlash 2 drafter");
  constexpr uint32_t kMaxLen = 4096, kSeqs = 2;
  l0::Context d0(0);
  bool ok = false;
  if (tp) {
    l0::Context d1(d0, 1);
    if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
      std::printf("muse_media_test: SKIP (no access between card 0 and card 1)\n");
      return 77;
    }
    runtime::muse::MuseTpEngine eng(d0, d1, snap, kMaxLen, /*taps=*/true, w4a8, /*deterministic=*/false, kSeqs);
    if (!drafter.empty()) eng.attach_drafter(drafter);
    ok = run(eng);
  } else {
    runtime::muse::MuseEngine eng(d0, snap, kMaxLen, /*taps=*/true, w4a8, /*deterministic=*/false, kSeqs);
    if (!drafter.empty()) eng.attach_drafter(drafter);
    ok = run(eng);
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
