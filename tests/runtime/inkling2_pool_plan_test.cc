// Inkling 2 Mini's --max-num-seqs plans (host, the checkpoint's headers; no device): every prompt pass (l0, l0-int8)
// x KV form (bf16, int8; l0-int8 runs on int8) x mode (one card N 1..4, replica N 2..8, tp N 1..8) x drafter
// (DFlash 2, off; DSpark at N = 1) x --max-len auto / 1,048,576, on two 32 GB cards:
//   inkling2_pool_plan_test <snapshot> <DFlash 2 drafter folder>
// --max-len auto starts in every combination; 1,048,576 starts under tp with the int8 cache and is refused
// elsewhere with its reason; a pool's every request reaches its cap and the pool fits with the reserve while one more
// page does not; N above a mode's limit, DSpark beside N > 1 and the DFlash 2 drafter beside tp N > 4 are refused.
// Prints the pools (the docs' table).
//
// Then the same combinations with the vision tower's bytes (what b70-serve plans at the default --vision-max-pixels,
// 4,194,304: cli::InklingVisionSide::planned_bytes) kept off card 0 - one card and
// replica's card 0, tp's first card, replica-tp's pool on each pair (3 to 16 requests) - at --max-len
// auto and 1,048,576: every combination that starts without
// the tower starts with it at auto, each card's plan fits with the tower on card 0 (and not the next page / 256
// positions), the context never grows, and 1,048,576 starts wherever it started without the tower or is refused naming
// what fits; prints the context lost per mode.
#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>

#include "check.h"
#include "fp32_operands_env.h"
#include "cli/inkling2_decode.h"
#include "cli/inkling_vision_side.h"
#include "cli/pipeline_args.h"
#include "runtime/inkling2/inkling2_tp_split.h"

namespace {
namespace ri = runtime::inkling2;
using D = model::Inkling2Desc;
constexpr size_t kCapacity = 32'000'000'000ull;
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);
constexpr uint32_t kChunk = ri::kPrefillRows, kMillion = D::trained_max_len;

std::string refusal(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

// A pool (one card's, each card's under replica, or both tp cards'): fits, one more page does not unless the pool
// already holds `seqs` requests at the cap (the limit `top`).
void check_pool(const loader::Inkling2Checkpoint& c, const runtime::PoolShape& s, bool draft, bool kv8, bool int8_pass,
                bool tp, uint32_t top = kMillion) {
  CHECK(s.pages > 0 && s.cap > 0 && s.cap <= s.positions() && s.cap % runtime::kMaxLenQuantum == 0);
  for (uint32_t r = 0; r < (tp ? 2u : 1u); ++r) {
    const auto& w = tp ? ri::tp_weights(c.desc(), c.layout(), r).layout : c.layout();
    const ri::Tp part = tp ? ri::Tp{r, 2} : ri::Tp{};
    CHECK(ri::pool_sizes(c.desc(), w, s, draft, kChunk, kv8, int8_pass, part).memory().total() <= kCapacity - kReserve);
  }
  bool more_fits = true;
  for (uint32_t r = 0; r < (tp ? 2u : 1u); ++r) {
    const auto& w = tp ? ri::tp_weights(c.desc(), c.layout(), r).layout : c.layout();
    const ri::Tp part = tp ? ri::Tp{r, 2} : ri::Tp{};
    runtime::PoolShape more = s;
    ++more.pages;
    more.cap = std::min<uint32_t>(more.pages * runtime::kKvPage, top);
    more_fits = more_fits &&
                ri::pool_sizes(c.desc(), w, more, draft, kChunk, kv8, int8_pass, part).memory().total() <=
                    kCapacity - kReserve;
  }
  CHECK(!more_fits || s.pages == s.seqs * runtime::kv_pages(top));
}

// What a mode plans for the context: the positions served (0: refused), with `vision` bytes kept off card 0.
struct Plan {
  uint32_t len = 0;
  std::string why;
};
Plan one_card(const loader::Inkling2Checkpoint& c, cli::MaxLenArg length, uint32_t n, bool draft, bool kv8,
              bool int8_pass, size_t vision) {
  Plan p;
  p.why = refusal([&] {
    if (n == 1) {
      p.len = cli::inkling2::served_max_len(c.desc(), c.layout(), kCapacity, kReserve, length, draft, kChunk, kv8,
                                            int8_pass, vision);
      CHECK(ri::sizes(c.desc(), c.layout(), p.len, draft, kChunk, kv8, int8_pass).memory().total() <=
            kCapacity - kReserve - vision);
      return;
    }
    const auto s = cli::inkling2::served_pool(c.desc(), c.layout(), kCapacity, kReserve, length, n, draft, kChunk, kv8,
                                              int8_pass, vision);
    CHECK(ri::pool_sizes(c.desc(), c.layout(), s, draft, kChunk, kv8, int8_pass).memory().total() <=
          kCapacity - kReserve - vision);
    p.len = s.cap;
  });
  return p;
}
Plan tp_plan(const loader::Inkling2Checkpoint& c, cli::MaxLenArg length, uint32_t n, bool draft, bool kv8,
             bool int8_pass, size_t vision) {
  Plan p;
  p.why = refusal([&] {
    if (n == 1) {
      const uint32_t fits =
          ri::tp_max_len_that_fits(c.desc(), c.layout(), kCapacity, kReserve, draft, kChunk, kv8, int8_pass, vision);
      if (fits == 0 || (!length.is_auto && fits < length.value))   // b70-serve's refusal names the tower's share
        throw std::runtime_error("tp N 1 holds " + std::to_string(fits) + " positions." +
                                 cli::inkling2::tower_note(vision));
      p.len = length.is_auto ? fits : length.value;
      for (uint32_t r = 0; r < 2; ++r)
        CHECK(ri::sizes(c.desc(), ri::tp_weights(c.desc(), c.layout(), r).layout, p.len, draft, kChunk, kv8, int8_pass,
                        ri::Tp{r, 2}).memory().total() <= kCapacity - kReserve - (r == 0 ? vision : 0));
      return;
    }
    const auto s = cli::inkling2::served_tp_pool(c.desc(), c.layout(), kCapacity, kReserve, length, n, draft, kChunk,
                                                 kv8, int8_pass, vision);
    for (uint32_t r = 0; r < 2; ++r)
      CHECK(ri::pool_sizes(c.desc(), ri::tp_weights(c.desc(), c.layout(), r).layout, s, draft, kChunk, kv8, int8_pass,
                           ri::Tp{r, 2}).memory().total() <= kCapacity - kReserve - (r == 0 ? vision : 0));
    p.len = s.cap;
  });
  return p;
}
// --parallel replica-tp's pair with `n` requests in all (3 and up: a pair's pool holds two or more, check_seqs):
// b70-serve plans one pool shape for both pairs at a pair's requests (cli::per_pair_requests), with the tower's bytes
// off each pair's first card
Plan pairs_plan(const loader::Inkling2Checkpoint& c, cli::MaxLenArg length, uint32_t n, bool draft, bool kv8,
                bool int8_pass, size_t vision) {
  Plan p;
  p.why = refusal([&] {
    const auto s = cli::inkling2::served_tp_pool(c.desc(), c.layout(), kCapacity, kReserve, length,
                                                 cli::per_pair_requests(n, 2), draft, kChunk, kv8, int8_pass, vision);
    for (uint32_t r = 0; r < 2; ++r)
      CHECK(ri::pool_sizes(c.desc(), ri::tp_weights(c.desc(), c.layout(), r).layout, s, draft, kChunk, kv8, int8_pass,
                           ri::Tp{r, 2}).memory().total() <= kCapacity - kReserve - (r == 0 ? vision : 0));
    p.len = s.cap;
  });
  return p;
}
// Every combination with and without the tower; the losses at auto by mode, the largest of each
void vision_plans(const loader::Inkling2Checkpoint& dspark, const loader::Inkling2Checkpoint& dflash,
                  const std::string& snapshot) {
  const size_t tower = cli::InklingVisionSide::planned_bytes(snapshot, 4194304);
  const cli::MaxLenArg automatic{true, 0}, million{false, kMillion};
  struct Loss {
    const char* mode;
    uint32_t most = 0;
    uint32_t at_million_refused = 0;
  };
  std::vector<Loss> loss = {{"one card"}, {"replica"}, {"tp"}, {"replica-tp"}};
  uint32_t combos = 0;
  for (const bool int8_pass : {false, true})
    for (const bool kv8 : {false, true}) {
      if (int8_pass && !kv8) continue;
      for (const int drafter : {0, 1, 2}) {
        const loader::Inkling2Checkpoint& c = drafter == 2 ? dspark : dflash;
        const bool draft = drafter != 0;
        for (const cli::MaxLenArg length : {automatic, million}) {
          // [mode, requests] -> the plan without and with the tower
          const auto compare = [&](size_t mode, const Plan& without, const Plan& with, uint32_t n) {
            ++combos;
            if (length.is_auto) {   // auto starts wherever it started, at most the context it had
              CHECK(without.why.empty() && with.why.empty() && with.len > 0 && with.len <= without.len);
              loss[mode].most = std::max(loss[mode].most, without.len - with.len);
            } else if (without.why.empty()) {   // 1,048,576: starts with the tower, or is refused naming what fits
              if (!with.why.empty()) {
                ++loss[mode].at_million_refused;
                std::printf("with the tower, %s N %u, %s %s, drafter %s, --max-len 1048576: %s\n", loss[mode].mode, n,
                            int8_pass ? "l0-int8" : "l0", kv8 ? "int8" : "bf16",
                            drafter == 0 ? "off" : drafter == 1 ? "DFlash 2" : "DSpark", with.why.c_str());
                CHECK(with.why.find("--vision off") != std::string::npos);   // the refusal says where the context went
              }
            } else {
              CHECK(!with.why.empty());   // refused without the tower: the tower does not make it start
            }
          };
          for (uint32_t n = 1; n <= ri::kMaxSeqs; ++n) {
            if (drafter == 2 && n > 1) continue;
            compare(0, one_card(c, length, n, draft, kv8, int8_pass, 0),
                    one_card(c, length, n, draft, kv8, int8_pass, tower), n);
          }
          for (uint32_t n = 2; n <= 2 * ri::kMaxSeqs; ++n) {   // card 0 holds the tower, card 1 plans without
            if (drafter == 2 && n > 2) continue;
            const uint32_t card0 = (n + 1) / 2;
            compare(1, one_card(c, length, card0, draft, kv8, int8_pass, 0),
                    one_card(c, length, card0, draft, kv8, int8_pass, tower), n);
          }
          for (uint32_t n = 3; n <= 2 * ri::kMaxTpSeqs; ++n) {   // each pair a tp pool, the tower on pair 0's card 0
            if (drafter == 2) continue;   // DSpark serves one request
            compare(3, pairs_plan(c, length, n, draft, kv8, int8_pass, 0),
                    pairs_plan(c, length, n, draft, kv8, int8_pass, tower), n);
          }
          for (uint32_t n = 1; n <= ri::kMaxTpSeqs; ++n) {
            if (drafter == 2 && n > 1) continue;
            compare(2, tp_plan(c, length, n, draft, kv8, int8_pass, 0),
                    tp_plan(c, length, n, draft, kv8, int8_pass, tower), n);
          }
        }
      }
    }
  for (const Loss& l : loss)
    std::printf("vision tower (%.2f GB on card 0), %s: at most %u positions lost at --max-len auto; 1,048,576 refused "
                "with the tower in %u combinations\n", tower / 1e9, l.mode, l.most, l.at_million_refused);
  std::printf("inkling2_pool_plan_test: %u combinations with the vision tower\n", combos);
}
}  // namespace

int main(int argc, char** argv) {
  fp32_operands_from_env();   // the *_fp32_operands twin: the fp32 forms' plans
  CHECK_EQ(argc, 3);
  const loader::Inkling2Checkpoint dspark(argv[1]);
  const loader::Inkling2Checkpoint dflash(argv[1], argv[2]);
  const cli::MaxLenArg automatic{true, 0}, million{false, kMillion};
  uint32_t combos = 0;
  // the pools the docs quote: [kv8][seqs] one card, [kv8][seqs] tp (l0, DFlash 2)
  uint32_t one[2][ri::kMaxSeqs + 1] = {}, two[2][ri::kMaxTpSeqs + 1] = {};
  for (const bool int8_pass : {false, true})
    for (const bool kv8 : {false, true}) {
      if (int8_pass && !kv8) continue;
      for (const int drafter : {0, 1, 2}) {   // off, DFlash 2, DSpark (N = 1)
        const loader::Inkling2Checkpoint& c = drafter == 2 ? dspark : dflash;
        const bool draft = drafter != 0;
        const auto& w = c.layout();
        const auto& cd = c.desc();
        const char* form = kv8 ? "int8" : "bf16";
        const char* pass = int8_pass ? "l0-int8" : "l0";
        const char* who = drafter == 0 ? "off" : drafter == 1 ? "DFlash 2" : "DSpark";
        uint32_t tp_cap[ri::kMaxTpSeqs + 1] = {};   // the auto pools' caps, which the 1,048,576 run reads
        for (const bool full : {false, true}) {
          const cli::MaxLenArg length = full ? million : automatic;
          // one card, N 1..4 (N = 1: the one-request planner)
          for (uint32_t n = 1; n <= ri::kMaxSeqs; ++n) {
            if (drafter == 2 && n > 1) continue;
            ++combos;
            const auto run = [&] {
              if (n == 1) {
                const uint32_t len = cli::inkling2::served_max_len(cd, w, kCapacity, kReserve, length, draft, kChunk,
                                                                   kv8, int8_pass);
                if (!full) std::printf("one card N 1, %s %s, drafter %s: %u positions\n", pass, form, who, len);
                return;
              }
              const auto s = cli::inkling2::served_pool(cd, w, kCapacity, kReserve, length, n, draft, kChunk, kv8,
                                                        int8_pass);
              check_pool(c, s, draft, kv8, int8_pass, false);
              CHECK(!full || s.cap == kMillion);
              if (!full) {
                std::printf("one card N %u, %s %s, drafter %s: %u pages (%llu positions), one request up to %u\n", n,
                            pass, form, who, s.pages, (unsigned long long)s.positions(), s.cap);
                if (!int8_pass && drafter == 1) one[kv8][n] = s.pages;
              }
            };
            const std::string why = refusal(run);
            CHECK(full ? !why.empty() : why.empty());   // one card never holds 1,048,576
            if (full) {
              if (n > 1) {   // the refusal names two cards with the int8 cache where they hold it
                const auto two_cards = ri::tp_pool_that_fits(cd, w, std::min(n, ri::kMaxTpSeqs), kCapacity, kReserve,
                                                             kMillion, draft, kChunk, true, int8_pass, 0);
                CHECK((why.find(cli::inkling2::kTwoCardFlags) != std::string::npos) ==
                      (two_cards.pages != 0 && two_cards.cap >= kMillion));
              }
              if (n == 2 && !int8_pass && drafter == 1) std::printf("one card N 2 refusal (%s): %s\n", form, why.c_str());
            }
          }
          // replica N 2..8: N = 2 one request a card (the one-request engines), else card 0 the odd request's pool
          for (uint32_t n = 2; n <= 2 * ri::kMaxSeqs; ++n) {
            if (drafter == 2 && n > 2) continue;
            ++combos;
            const uint32_t card0 = (n + 1) / 2, card1 = n / 2;
            const std::string why = refusal([&] {
              for (const uint32_t k : {card0, card1}) {
                if (k == 1)
                  (void)cli::inkling2::served_max_len(cd, w, kCapacity, kReserve, length, draft, kChunk, kv8, int8_pass);
                else
                  check_pool(c, cli::inkling2::served_pool(cd, w, kCapacity, kReserve, length, k, draft, kChunk, kv8,
                                                           int8_pass),
                             draft, kv8, int8_pass, false);
              }
            });
            CHECK(full ? !why.empty() : why.empty());
          }
          // tp N 1..16
          for (uint32_t n = 1; n <= ri::kMaxTpSeqs; ++n) {
            if (drafter == 2 && n > 1) continue;
            ++combos;
            const std::string why = refusal([&] {
              if (n == 1) {
                const uint32_t fits =
                    ri::tp_max_len_that_fits(cd, w, kCapacity, kReserve, draft, kChunk, kv8, int8_pass);
                if (fits == 0 || (full && fits < kMillion)) throw std::runtime_error("tp N 1 does not fit");
                if (!full) std::printf("tp N 1, %s %s, drafter %s: %u positions\n", pass, form, who, fits);
                return;
              }
              const auto s = cli::inkling2::served_tp_pool(cd, w, kCapacity, kReserve, length, n, draft, kChunk, kv8,
                                                           int8_pass);
              check_pool(c, s, draft, kv8, int8_pass, true);
              if (!full) {
                std::printf("tp N %u, %s %s, drafter %s: %u pages (%llu positions), one request up to %u\n", n, pass,
                            form, who, s.pages, (unsigned long long)s.positions(), s.cap);
                if (!int8_pass && drafter == 1) two[kv8][n] = s.pages;
              }
            });
            // 1,048,576 on tp needs the int8 cache; beside the int8 prompt pass's s4 experts (3.6 GB a card) it holds
            // while the pool's every request still reaches it at auto
            if (!full) {
              CHECK(why.empty());
              if (n > 1) tp_cap[n] = cli::inkling2::served_tp_pool(cd, w, kCapacity, kReserve, length, n, draft,
                                                                   kChunk, kv8, int8_pass).cap;
            } else if (!kv8) {
              CHECK(!why.empty());
              if (n > 1) {   // the refusal names the int8 cache where it holds the length
                const auto int8 = ri::tp_pool_that_fits(cd, w, n, kCapacity, kReserve, kMillion, draft, kChunk, true,
                                                        int8_pass, 0);
                CHECK((why.find(cli::inkling2::kInt8CacheFlag) != std::string::npos) ==
                      (int8.pages != 0 && int8.cap >= kMillion));
              }
            } else if (n == 1) {   // the one-request planner
              std::printf("tp N 1, %s int8, drafter %s, --max-len 1048576: %s\n", pass, who, why.empty() ? "starts" : why.c_str());
            } else if (!int8_pass) {
              CHECK(why.empty());
            } else {
              CHECK(why.empty() == (tp_cap[n] == kMillion));
              if (!why.empty()) std::printf("tp N %u, l0-int8, drafter %s, --max-len 1048576: %s\n", n, who, why.c_str());
            }
          }
        }
      }
    }
  // N above the modes' limits and DSpark beside N > 1 are refused before the device
  CHECK(!refusal([] { cli::inkling2::check_seqs("1", 9, "auto"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("1", 8, "auto"); }).empty());
  CHECK(!refusal([] { cli::inkling2::check_seqs("replica", 17, "auto"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("replica", 16, "dflash"); }).empty());
  CHECK(!refusal([] { cli::inkling2::check_seqs("tp", 17, "auto"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("tp", 16, "off"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("tp", 16, "dflash"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("1", 1, "mtp"); }).empty());
  CHECK(!refusal([] { cli::inkling2::check_seqs("tp", 2, "mtp"); }).empty());
  std::printf("one card N 4: %u pages bf16 / %u int8, N 8: %u / %u; tp N 4: %u / %u, N 8: %u / %u (l0, DFlash 2)\n",
              one[0][4], one[1][4], one[0][8], one[1][8], two[0][4], two[1][4], two[0][8], two[1][8]);
  vision_plans(dspark, dflash, argv[1]);
  std::printf("inkling2_pool_plan_test OK (%u combinations)\n", combos);
  return 0;
}
