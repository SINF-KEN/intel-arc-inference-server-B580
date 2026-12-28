// `--parallel tp` (runtime/inkling2/inkling2_tp_engine.h) against itself, bitwise where the order is kept:
//   inkling2_tp_test SNAPSHOT PROMPT [kv8|int8] [rows=N] [dflash=DIR]
// The prompt (synthetic ids, then PROMPT's) in 2,048-row chunks (rows=N: N), two in flight with the all-reduces on the
// copy engine, its bytes' digest printed (one build against another), against the same ids one chunk a prefill call
// (one chunk in flight): every cache and history on both cards, the head's logits and first id; the tensors both cards
// hold whole equal between the cards after the prompt, after plain steps and after drafted steps; then the prompt with
// the prefix cache's hook (each mid-prompt block end and the grid point - the last multiple of 64 - from the cards'
// shadows while the next chunks run), and from each stored point a restore that prefills the rest: every cache and
// history but the rings (a restore brings back their window's rows only) and the logits equal the uncached run; from
// the prompt-end snapshot (a repeated prompt, nothing prefilled) the plain ids equal the cold run's; the prompt cut off
// the 64-grid in two calls: the logits and first id of one call; the prompt stopped by its hook at the first stored
// point (a cancelled request), then a pass with a crossing's word left out: a step is refused, and a restore of that
// point with no reset between prefills the rest to the uncached run's bytes; a prompt shorter than the window restored
// over a longer one's rings: its rows, zeros before them. Ids against one card are the f32 judge's
// (inkling2_decode_test ... tp). kv8: the int8 cache; int8: the int8 prompt pass on it. Two cards; skipped (77) with
// one.
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "runtime/lost_word.h"
#include "runtime/inkling2/inkling2_tp_engine.h"
#include "runtime/inkling2_prefill_test_access.h"

namespace {
namespace ink = runtime::inkling2;
using D = model::Inkling2Desc;
using Access = ink::PrefillTestAccess;
constexpr uint32_t kMaxLen = 12288, kPlain = 32, kDrafted = 48;
// PrefillTestAccess::state's order: the cards' halves, the tensors both hold whole, the drafter's caches (the cards'
// heads, its layers split).
constexpr std::array kNames{"full k", "full v", "ring k", "ring v", "conv k", "conv v", "conv attention", "conv MoE",
                            "drafter full k", "drafter full v", "drafter ring k", "drafter ring v"};
constexpr bool kWhole[] = {false, false, false, false, false, false, true, true, false, false, false, false};

std::vector<uint32_t> read_prompt(const char* path) {
  std::ifstream file(path);
  std::vector<uint32_t> prompt;
  for (uint32_t id; file >> id;) prompt.push_back(id);
  CHECK(file.eof() && !prompt.empty());
  return prompt;
}

std::vector<std::byte> download(l0::Context& ctx, const l0::Mem* src) {
  std::vector<std::byte> out(src ? src->size() : 0);
  if (src) l0::CmdList::immediate(ctx).copy(out.data(), src->ptr(), out.size());
  return out;
}

// Each card's state tensors (and the int8 scales): [card][tensor].
using State = std::array<std::vector<std::vector<std::byte>>, 2>;
State state(ink::TpEngine& tp) {
  State out;
  for (uint32_t c = 0; c < 2; ++c) {
    auto& e = tp.card(c);
    l0::Context& ctx = *Access::context(e);
    for (const auto* m : Access::state(e)) out[c].push_back(download(ctx, m));
    for (const auto* m : Access::scales(e)) out[c].push_back(download(ctx, m));
  }
  return out;
}

std::vector<float> logits(ink::TpEngine& tp) {
  std::vector<float> out(D::vocab_used);
  tp.read_prefill_logits(out);
  return out;
}

// The prompt pass's bytes in one number (FNV-1a over both cards' tensors and the logits), printed: one build's prompt
// pass against another's.
uint64_t digest(const State& s, const std::vector<float>& top) {
  uint64_t h = 14695981039346656037u;
  const auto add = [&](std::span<const std::byte> bytes) {
    for (const std::byte b : bytes) h = (h ^ uint64_t(b)) * 1099511628211u;
  };
  for (const auto& card : s)
    for (const auto& tensor : card) add(tensor);
  add(std::as_bytes(std::span(top)));
  return h;
}

// The tensors both cards hold whole are the same bytes on both.
void replicated(const State& s, const char* when) {
  for (size_t i = 0; i < std::size(kWhole); ++i)
    if (kWhole[i] && s[0][i] != s[1][i]) {
      std::fprintf(stderr, "%s: %s differs between the cards\n", when, kNames[i]);
      CHECK(false);
    }
  std::printf("%s: the replicated tensors equal on both cards\n", when);
}

// rings: false after a restore - a restore brings back the window's rows, not the older ones a ring still holds.
void same(const State& a, const State& b, const std::vector<float>& la, const std::vector<float>& lb, const char* what,
          bool rings = true) {
  bool equal = true;
  for (uint32_t c = 0; c < 2; ++c)
    for (size_t i = 0; i < a[c].size(); ++i) {
      if (!rings && (i == 2 || i == 3 || i == 10 || i == 11)) continue;
      const auto miss = std::mismatch(a[c][i].begin(), a[c][i].end(), b[c][i].begin());
      if (miss.first == a[c][i].end()) continue;
      equal = false;
      std::fprintf(stderr, "%s: card %u's %s differs at byte %zu of %zu\n", what, c,
                   i < kNames.size() ? kNames[i] : "int8 scales", size_t(miss.first - a[c][i].begin()), a[c][i].size());
    }
  for (size_t i = 0; i < la.size(); ++i) equal = equal && std::bit_cast<uint32_t>(la[i]) == std::bit_cast<uint32_t>(lb[i]);
  CHECK(equal);
  std::printf("%s: every cache, history and logit equal\n", what);
}

bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}
}  // namespace

int main(int argc, char** argv) {
  // A last argument dflash=DIR: the DFlash 2 drafter in DSpark's place, whole on both cards.
  std::string dflash;
  if (argc >= 4 && std::string_view(argv[argc - 1]).starts_with("dflash=")) dflash = argv[--argc] + 7;
  // rows=N: the chunk's rows (2,048; 4,096 is what the engine takes from 8,192 ids on)
  uint32_t chunk = 2048;
  if (argc >= 4 && std::string_view(argv[argc - 1]).starts_with("rows=")) chunk = uint32_t(std::stoul(argv[--argc] + 5));
  CHECK(argc == 3 || (argc == 4 && (std::string_view(argv[3]) == "kv8" || std::string_view(argv[3]) == "int8")));
  const bool int8_pass = argc == 4 && std::string_view(argv[3]) == "int8";
  const bool kv8 = argc == 4;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);   // each line as it is printed, a crash included
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: two cards are needed\n");
    return 77;
  }
  const loader::Inkling2Checkpoint checkpoint(argv[1], dflash);
  const auto brief = read_prompt(argv[2]);
  std::vector<uint32_t> prompt(9000);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 20 + (i * 131) % 509;
  prompt.insert(prompt.end(), brief.begin(), brief.end());
  CHECK(prompt.size() + kDrafted + 8 <= kMaxLen);

  l0::Context card0(0);
  l0::Context card1(card0, 1);
  // a prompt pass's bound of 4 s (the lost crossing below): under the 5 s after which the driver takes a waiting list
  // for a hung one
  ink::TpEngine tp(card0, card1, checkpoint, kMaxLen, true, chunk, kv8, int8_pass, 30000, 4000);
  std::printf("tp: %zu prompt ids, %u-row chunks\n", prompt.size(), chunk);

  // Two chunks in flight against one chunk a call.
  tp.reset();
  const uint32_t first = tp.prefill(prompt, chunk);
  const auto overlapped = state(tp);
  const auto top = logits(tp);
  replicated(overlapped, "after the prompt");
  std::printf("the prompt pass's caches, histories and logits: digest %016llx\n",
              static_cast<unsigned long long>(digest(overlapped, top)));
  tp.reset();
  uint32_t alone = 0;
  for (size_t at = 0; at < prompt.size(); at += chunk)
    alone = tp.prefill({prompt.data() + at, std::min<size_t>(chunk, prompt.size() - at)}, chunk);
  CHECK_EQ(alone, first);
  same(overlapped, state(tp), top, logits(tp), "two chunks in flight against one at a time");

  // Plain then drafted steps: the cards stay equal (TpEngine also checks every step's ids on both).
  uint32_t next = first;
  std::vector<uint32_t> plain;
  for (uint32_t i = 0; i < kPlain; ++i) {
    plain.push_back(next);
    next = tp.append(next);
  }
  replicated(state(tp), "after plain steps");
  tp.reset();
  next = tp.prefill(prompt, chunk);
  std::vector<uint32_t> drafted;
  while (drafted.size() < kDrafted)
    next = tp.step_drafted(next, std::min(7u, kDrafted - uint32_t(drafted.size()) - 1), drafted);
  replicated(state(tp), "after drafted steps");
  uint32_t agree = 0;
  while (agree < kPlain && plain[agree] == drafted[agree]) ++agree;
  std::printf("drafted ids agree with plain ids for the first %u of %u\n", agree, kPlain);

  // The prefix cache: each mid-prompt snapshot point (the block ends and the prompt's last multiple of 64) stored
  // from the shadows, then restored and the rest prefilled.
  struct Stored {
    uint32_t end;
    std::vector<std::byte> state, kv;
  };
  std::vector<Stored> stored;
  tp.reset();
  tp.set_block_hook([&](uint32_t end, bool) {
    auto& s = stored.emplace_back(Stored{end, std::vector<std::byte>(tp.state_bytes()), {}});
    tp.save_state(s.state.data());
    s.kv.resize(tp.kv_bytes(end));
    tp.save_kv(0, end, s.kv.data());
  });
  CHECK_EQ(tp.prefill(prompt, chunk), first);
  tp.set_block_hook({});
  same(overlapped, state(tp), top, logits(tp), "the hooked prompt");
  CHECK(stored.size() >= 3 && stored.back().end == prompt.size());
  for (const auto& s : stored) {
    tp.reset();
    tp.load_state(s.state.data(), s.end);
    tp.load_kv(0, s.end, s.kv.data());
    if (s.end == prompt.size()) {   // the whole prompt (a repeated request): its plain steps are the cold run's
      std::vector<uint32_t> again;
      for (next = first; again.size() < kPlain;) {
        again.push_back(next);
        next = tp.append(next);
      }
      CHECK(again == plain);
      std::printf("restored at the prompt's end: %u plain ids equal the cold run's\n", kPlain);
      continue;
    }
    CHECK_EQ(tp.prefill({prompt.data() + s.end, prompt.size() - s.end}, chunk), first);
    const auto label = "restored at " + std::to_string(s.end) + ", the rest prefilled";
    same(overlapped, state(tp), top, logits(tp), label.c_str(), false);
  }
  // A prompt shorter than the window, restored over the rings of a longer one: its rows and the zeros of the positions
  // before 0, on each card.
  {
    constexpr uint32_t n = 600, before = D::window - 1 - n;
    tp.reset();
    const uint32_t id = tp.prefill({prompt.data(), n}, chunk);
    std::vector<std::byte> stored_state(tp.state_bytes()), stored_kv(tp.kv_bytes(n));
    tp.save_state(stored_state.data());
    tp.save_kv(0, n, stored_kv.data());
    const State cold = state(tp);
    const uint32_t cold_next = tp.append(id);
    tp.reset();
    (void)tp.prefill(prompt, chunk);
    tp.load_state(stored_state.data(), n);
    tp.load_kv(0, n, stored_kv.data());
    const State got = state(tp);
    for (uint32_t c = 0; c < 2; ++c)
      for (const size_t i : {size_t(2), size_t(3)}) {   // ring k, ring v: [visit][slot][row]
        const size_t row = size_t(D::kv_n) / 2 * sizeof(uint16_t), ring = ink::kRing * row;
        CHECK(got[c][i].size() % ring == 0);
        for (size_t v = 0; v < got[c][i].size(); v += ring) {
          CHECK(std::memcmp(&got[c][i][v], &cold[c][i][v], n * row) == 0);
          const auto* zeros = &got[c][i][v + ring - before * row];
          CHECK(std::all_of(zeros, zeros + before * row, [](std::byte b) { return b == std::byte{0}; }));
        }
      }
    CHECK_EQ(tp.append(id), cold_next);
    std::printf("restored at %u, under the window: its rows, zeros before them, the next id equal\n", n);
  }
  // a cut off the 64-grid: Inkling has no linear attention, so its prompt pass gives the same bytes wherever it is cut
  for (const size_t x : {prompt.size() / 64 * 64 - 13, prompt.size() / 64 * 64 - 77}) {
    tp.reset();
    (void)tp.prefill({prompt.data(), x}, chunk);
    const uint32_t c = tp.prefill({prompt.data() + x, prompt.size() - x}, chunk);
    const bool off = c == first && logits(tp) == top;
    std::printf("cut at %zu (off the grid), the rest prefilled: first id %u / %u, logits %s\n", x, first, c,
                off ? "bitwise" : "DIFFER");
    CHECK(off);
  }
  // The prompt pass stopped by its hook once the first point is stored, as the prefix cache stops a cancelled one.
  Stored cut{};
  tp.reset();
  tp.set_block_hook([&](uint32_t end, bool) {
    cut.end = end;
    cut.state.resize(tp.state_bytes());
    tp.save_state(cut.state.data());
    cut.kv.resize(tp.kv_bytes(end));
    tp.save_kv(0, end, cut.kv.data());
    throw std::runtime_error("cancelled");
  });
  CHECK(throws([&] { (void)tp.prefill(prompt, chunk); }));
  tp.set_block_hook({});
  CHECK(cut.end == stored.front().end && cut.state == stored.front().state && cut.kv == stored.front().kv);
  const auto retry = [&](const char* what) {   // the same prompt again: its restore calls no reset
    CHECK(throws([&] { (void)tp.append(first); }));
    tp.load_state(cut.state.data(), cut.end);
    tp.load_kv(0, cut.end, cut.kv.data());
    CHECK_EQ(tp.prefill({prompt.data() + cut.end, prompt.size() - cut.end}, chunk), first);
    same(overlapped, state(tp), top, logits(tp), what, false);
  };
  retry("restored after a prompt pass its hook stopped");
  if (real_word) {   // the first word: card 1's, for card 0's rows
    tp.reset();
    CHECK(word_lost(1, [&] { (void)tp.prefill(prompt, chunk); }));
    retry("restored after a prompt pass with a lost crossing");
  }
  std::printf("inkling2_tp_test: PASS\n");
}
