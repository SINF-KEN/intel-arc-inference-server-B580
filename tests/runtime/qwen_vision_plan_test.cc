// The vision tower's VRAM in b70-serve's plans of Qwen3.8-27B (runtime::Engine's model), host only, through the CLI's
// own planners: cli::served_max_len, served_pool and served_chunk_cap (settle's arithmetic: one card, each --parallel
// replica card), cli::served_tp_pair (cli::TpPair's: tp, each replica-tp pair), cli::tower_bytes_on (which card or pair
// runs the tower) and cli::VisionSide::planned_bytes (the tower's bytes at the default --vision-max-pixels). Every
// combination b70-serve starts - one card 1..8 requests, replica 2..16 (card 0 the odd one), tp 1..8 (4 beside a
// drafter), replica-tp 1..16 on two pairs (8 beside a drafter) x --prefill-backend l0 / l0-int8 (on the int8 cache)
// x --kv-cache bf16 / int8 x no proposer / MTP / DFlash 2 / DSpine (their int4 exports) x --max-len auto / 32768 /
// 262144 - is planned with the tower and without:
//   1. auto and 32768 start in every combination either way; 262144 starts with the tower wherever it starts without
//      it, or is refused naming the tower's share ("--vision off"); the refusals are printed;
//   2. each plan with the tower fits with the tower's bytes beside the reserve on the card that runs it, and serves at
//      most the context (or pool) it served without; where memory held the plan without the tower (one request below
//      the trained context, a pool short of its requests at the cap) the one with it is smaller - the tower's bytes
//      are off that card - by less than the tower's bytes over a position's (and a quantum's slack);
//   3. replica's card 1 and replica-tp's second pair plan the text alone: where memory holds them, card 0 (pair 0),
//      with the same requests, serves less than they do;
//   4. the context each mode loses at auto, printed (docs/17-running-models.md's images section);
//   5. the prompt pass's resident slabs' budget (cli::served_spare, TpPairPlan::spare) is what each card's plan, the
//      reserve and the tower on it leave of the card;
//   6. without --vision (no tower directory) every engine b70-serve builds binds the plain attention writers
//      (cli::mrope_builds false), whose kernels read no rope shift; with one, the M-RoPE builds.
//   7. the same holds at the flags the loop leaves at b70-serve's defaults: --prefill-chunk 1024 and 8192, the tower at
//      --vision-max-pixels 1048576 and 16777216, tp on cards 4 GB apart (either card the smaller).
// qwen_vision_plan_test <tests/vision/fixtures> <DFlash 2 config.json> <DSpine config.json>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

#include "check.h"
#include "cli/max_len.h"
#include "cli/parallel_auto.h"
#include "cli/pipeline_args.h"
#include "cli/tp_pair_plan.h"
#include "cli/vision_side.h"
#include "common/json.h"
#include "model/dflash.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/pipeline_plan.h"
#include "runtime/prefill_backend.h"
#include "runtime/tp_plan.h"

namespace {
using runtime::KvCache;
using runtime::PrefillBackend;

constexpr size_t kDevice = 32530000000ull;   // one B70 as memory_line() prints it
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);
constexpr uint32_t kTrained = 262144;
constexpr std::array<size_t, 2> kTwo{kDevice, kDevice};
constexpr std::array<size_t, 2> kTpWeights{size_t(10.56e9), size_t(10.56e9)};   // a tp card's slice
constexpr model::TpCrossing kCrossing = model::TpCrossing::Folded;
const char* const kProposer[] = {"-", "MTP", "DFlash 2", "DSpine"};

std::string refusal(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

// One combination of the flags b70-serve plans by.
struct Ask {
  PrefillBackend backend;
  KvCache kv;
  int proposer;   // kProposer's
  cli::MaxLenArg length;
  bool mtp() const { return proposer == 1; }
};
// The drafters' plan terms: one card's (the whole drafter) and a tp card's half; [0] DFlash 2, [1] DSpine.
struct Drafters {
  std::array<runtime::DrafterPlan, 2> one, tp;
  const runtime::DrafterPlan& of(const Ask& a, bool tp_card) const {
    static const runtime::DrafterPlan none;
    return a.proposer < 2 ? none : (tp_card ? tp : one)[a.proposer - 2];
  }
};

// What a plan serves: the context (one request) or the pool (several), 0 / its reason when refused.
struct Plan {
  uint32_t len = 0;
  runtime::PoolShape pool;
  std::string why;
  uint64_t served() const { return pool.pages != 0 ? pool.positions() : len; }
};

// The bytes a position of the cache takes on a card, the plan's own slope at `seqs` requests (what a lost position
// gives back): one request's context, or a pool's pages at a fixed cap.
size_t position_bytes(const model::ModelDesc& d, const Ask& a, size_t weights, const runtime::DrafterPlan& dr, bool tp,
                      uint32_t seqs) {
  const runtime::PrefillPath path{true, a.backend};
  const auto at = [&](uint32_t positions) {
    if (seqs > 1) {
      const runtime::PoolShape s{seqs, positions / runtime::kKvPage, 32768};
      return tp ? runtime::tp_plan_pool(d, kCrossing, s, weights, a.kv, path, a.mtp(), dr).total()
                : runtime::plan_pool(d, s, a.mtp(), weights, path, a.kv, dr).total();
    }
    return tp ? runtime::tp_card_plan(d, kCrossing, positions, weights, a.kv, path, a.mtp(), dr).total()
              : runtime::plan(d, positions, a.mtp(), weights, path, a.kv, dr).total();
  };
  return (at(131072) - at(65536)) / 65536;
}

// b70-serve's one-card engine (one card, a replica card) with `seqs` requests and `vision` bytes of tower beside it, in
// run()'s / serve_replica's order: the chunk the context is planned at (cli::planned_chunk_cap), the context or the
// pool (settle / settle_pool), the chunk cap the engine runs (settle_chunk_cap); the plan at it fits beside the reserve
// and the tower.
Plan one_engine(const model::ModelDesc& d, const Ask& a, const Drafters& dr, uint32_t seqs, size_t vision,
                uint32_t asked = 0) {
  const size_t weights =
      runtime::pp_weights(d, model::WeightKind::Int8).total() + (a.mtp() ? d.mtp_checkpoint_bytes() : 0);
  const runtime::DrafterPlan& drafter = dr.of(a, false);
  Plan p;
  p.why = refusal([&] {
    runtime::PrefillPath path{true, a.backend, cli::planned_chunk_cap(asked, d, a.length)};
    if (seqs > 1) {
      p.pool = cli::served_pool(d, seqs, a.mtp(), weights, kDevice, kReserve, kTrained, a.length, path, a.kv, drafter,
                                vision);
      p.len = uint32_t(p.pool.positions());
    } else {
      p.len = cli::served_max_len(d, a.mtp(), weights, kDevice, kReserve, kTrained, a.length, path, a.kv, drafter,
                                  vision);
    }
    path.chunk_cap = cli::served_chunk_cap(d, a.mtp(), weights, kDevice, kReserve, p.len, path, a.kv, drafter, asked,
                                           seqs > 1 ? &p.pool : nullptr, vision);
    const runtime::MemoryPlan m = seqs > 1 ? runtime::plan_pool(d, p.pool, a.mtp(), weights, path, a.kv, drafter)
                                           : runtime::plan(d, p.len, a.mtp(), weights, path, a.kv, drafter);
    CHECK(m.total() + kReserve + vision <= kDevice);
    // the prompt pass's resident slabs get what the plan, the reserve and the tower leave (settle_chunk_cap's spare)
    CHECK_EQ(cli::served_spare(d, a.mtp(), weights, kDevice, kReserve, p.len, path, a.kv, drafter,
                               seqs > 1 ? &p.pool : nullptr, vision),
             kDevice - m.total() - kReserve - vision);
  });
  return p;
}

// cli::TpPair's plan for a pair with `seqs` requests and `vision` bytes of tower on its first card; both cards' plans
// fit beside the reserve, card 0's beside the tower too.
Plan tp_pair(const model::ModelDesc& card, const Ask& a, const Drafters& dr, uint32_t seqs, size_t vision,
             uint32_t asked = 0, const std::array<size_t, 2>& cards = kTwo) {
  const runtime::DrafterPlan& drafter = dr.of(a, true);
  Plan p;
  p.why = refusal([&] {
    const cli::TpPairPlan t = cli::served_tp_pair(card, kCrossing, kTpWeights, cards, kReserve, kTrained, a.length,
                                                  seqs, asked, a.kv, a.backend, a.mtp(), drafter, vision);
    p.len = t.len;
    p.pool = t.pool;
    for (uint32_t r = 0; r < 2; ++r) {
      const runtime::MemoryPlan m =
          t.pool.pages != 0
              ? runtime::tp_plan_pool(card, kCrossing, t.pool, kTpWeights[r], a.kv, t.path, a.mtp(), drafter)
              : runtime::tp_card_plan(card, kCrossing, t.len, kTpWeights[r], a.kv, t.path, a.mtp(), drafter);
      CHECK(m.total() + kReserve + (r == 0 ? vision : 0) <= cards[r]);
      // the resident slabs' budget: what the plan, the reserve and (card 0) the tower leave
      CHECK_EQ(t.spare[r], cards[r] - m.total() - kReserve - (r == 0 ? vision : 0));
    }
  });
  return p;
}

// Whether memory, not the requests at the cap, held a plan: one request below the trained context (or the explicit
// length), a pool with fewer pages than its requests at the cap use.
bool memory_held(const Plan& p, uint32_t seqs, const Ask& a) {
  const uint32_t limit = a.length.is_auto ? kTrained : a.length.value;
  return p.pool.pages != 0 ? p.pool.pages < seqs * runtime::kv_pages(limit) : p.len < limit;
}

struct Totals {
  uint32_t combos = 0, refused_262144 = 0;
  uint64_t most_lost[4] = {};   // one card, replica card 0, tp, replica-tp pair 0
};

// `without` and `with` the tower on the card (pair) that runs it, `seqs` requests on it: (1) and (2) of the header
void compare(Totals& t, size_t mode, const Plan& without, const Plan& with, uint32_t seqs, const Ask& a, size_t tower,
             size_t pos_bytes, const char* what) {
  ++t.combos;
  if (a.length.is_auto || a.length.value == 32768) {   // starts either way
    if (!without.why.empty() || !with.why.empty())
      std::fprintf(stderr, "%s refused: %s / %s\n", what, without.why.c_str(), with.why.c_str());
    CHECK(without.why.empty() && with.why.empty());
  } else if (!without.why.empty()) {   // 262144 refused without the tower: the tower does not make it start
    CHECK(!with.why.empty());
    return;
  } else if (!with.why.empty()) {   // started without the tower; with it, refused naming the tower's share
    ++t.refused_262144;
    std::printf("with the tower, %s: %s\n", what, with.why.c_str());
    CHECK(with.why.find("--vision off gives it back") != std::string::npos);
    return;
  }
  if (!with.why.empty()) return;
  CHECK(with.served() <= without.served());
  if (memory_held(without, seqs, a)) {
    if (with.served() >= without.served() ||
        (without.served() - with.served()) * pos_bytes > tower + uint64_t(2) * runtime::kKvPage * pos_bytes)
      std::fprintf(stderr, "%s: %llu -> %llu positions with the tower, %zu B a position\n", what,
                   (unsigned long long)without.served(), (unsigned long long)with.served(), pos_bytes);
    CHECK(with.served() < without.served());   // the tower's bytes are off the card
    CHECK((without.served() - with.served()) * pos_bytes <= tower + uint64_t(2) * runtime::kKvPage * pos_bytes);
  }
  if (a.length.is_auto) t.most_lost[mode] = std::max(t.most_lost[mode], without.served() - with.served());
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  CHECK_EQ(argc, 4);
  CHECK(!cli::mrope_builds(""));
  CHECK(cli::mrope_builds("/models/qwen38/"));
  const model::ModelDesc& d = model::qwen38();
  const model::ModelDesc& card = model::tp_card_desc(d, kCrossing);
  // the tower's bytes as b70-serve plans them: Qwen3.8-27B's vision_config beside the release's image processor
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("qwen_vision_plan_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::filesystem::copy_file(std::string(argv[1]) + "/preprocessor_config.json", dir / "preprocessor_config.json");
  std::ofstream(dir / "config.json")
      << R"({"model_type": "qwen3_5", "vision_config": {"depth": 27, "hidden_size": 1152, "num_heads": 16,)"
      << R"( "intermediate_size": 4304, "out_hidden_size": 5120, "patch_size": 16, "spatial_merge_size": 2,)"
      << R"( "temporal_patch_size": 2, "num_position_embeddings": 2304, "hidden_act": "gelu_pytorch_tanh"}})";
  const size_t tower = cli::VisionSide::planned_bytes(dir.string() + "/", 4194304);
  // non-default --vision-max-pixels: a smaller tower scratch and the processor's own largest image
  const size_t towers[] = {cli::VisionSide::planned_bytes(dir.string() + "/", 1048576),
                           cli::VisionSide::planned_bytes(dir.string() + "/", 16777216)};
  CHECK(towers[0] < tower && towers[1] > tower);
  std::printf("vision tower at 4194304 pixels: Qwen3.8-27B (out_hidden 5120) %zu B = %.3f GB\n", tower, tower / 1e9);
  CHECK(tower > 1000000000ull && tower < 1500000000ull);
  // the drafters' int4 exports (the packed DFlash 2 drafter --spec auto takes), the candidate head beside them
  Drafters dr;
  for (const int i : {0, 1}) {
    std::ifstream f(argv[2 + i]);
    std::stringstream text;
    text << f.rdbuf();
    const model::DFlashDesc full = model::dflash_desc_from_config(common::json::parse(text.str()));
    dr.one[i] = runtime::dflash::drafter_plan(full, d.hidden, d.lm_int8.shape.N, loader::DraftFormat::Int4G64, true);
    dr.tp[i] = runtime::dflash::drafter_plan(model::dflash_tp_card_desc(full), card.hidden, card.lm_int8.shape.N,
                                             loader::DraftFormat::Int4G64, true);
  }
  // l0-int8 runs on the int8 cache: an explicit bf16 is refused before the device
  CHECK(!refusal([] { cli::int8_pass_kv(PrefillBackend::L0Int8, true, "bf16", KvCache::Bf16); }).empty());
  // the tower runs on the first card or pair alone
  CHECK(cli::tower_bytes_on(0, tower) == tower && cli::tower_bytes_on(1, tower) == 0);

  Totals t;
  const cli::MaxLenArg lengths[] = {{true, 0}, {false, 32768}, {false, kTrained}};
  for (const PrefillBackend backend : {PrefillBackend::L0, PrefillBackend::L0Int8})
    for (const KvCache kv : {KvCache::Bf16, KvCache::Int8}) {
      if (backend == PrefillBackend::L0Int8 && kv == KvCache::Bf16) continue;
      for (int proposer = 0; proposer < 4; ++proposer)
        for (const cli::MaxLenArg& length : lengths) {
          const Ask a{backend, kv, proposer, length};
          const std::string len_name = length.is_auto ? "auto" : std::to_string(length.value);
          const auto name = [&](const char* mode, uint32_t n) {
            return std::string(mode) + " " + std::to_string(n) + " request(s), " +
                   runtime::prefill_backend_name(backend) + " " + runtime::kv_cache_name(kv) + ", " +
                   kProposer[proposer] + ", --max-len " + len_name;
          };
          const auto one_pos = [&](uint32_t n) {
            return position_bytes(d, a, runtime::pp_weights(d, model::WeightKind::Int8).total(), dr.of(a, false), false,
                                  n);
          };
          const auto tp_pos = [&](uint32_t n) {
            return position_bytes(card, a, kTpWeights[0], dr.of(a, true), true, n);
          };
          Plan one[runtime::SlotDims::kMaxSeqs + 1][2], two[runtime::SlotDims::kMaxTpSeqs + 1][2];
          // one card: the tower on its card
          for (uint32_t n = 1; n <= runtime::SlotDims::kMaxSeqs; ++n) {
            for (const bool v : {false, true}) one[n][v] = one_engine(d, a, dr, n, v ? tower : 0);
            compare(t, 0, one[n][0], one[n][1], n, a, tower, one_pos(n), name("one card", n).c_str());
          }
          // replica: card 0 (the odd request) with the tower, card 1 without - its plan the text plan
          for (uint32_t n = 2; n <= 2 * runtime::SlotDims::kMaxSeqs; ++n) {
            const uint32_t s0 = (n + 1) / 2, s1 = n / 2;
            const Plan card0 = one_engine(d, a, dr, s0, cli::tower_bytes_on(0, tower));
            const Plan card1 = one_engine(d, a, dr, s1, cli::tower_bytes_on(1, tower));
            compare(t, 1, one[s0][0], card0, s0, a, tower, one_pos(s0), name("replica card 0 of", n).c_str());
            ++t.combos;
            CHECK(card1.why == one[s1][0].why && card1.served() == one[s1][0].served());
            if (s0 == s1 && card0.why.empty() && card1.why.empty() && memory_held(card1, s1, a))
              CHECK(card0.served() < card1.served());
          }
          // tp: the tower on card 0 of the pair
          for (uint32_t n = 1; n <= runtime::SlotDims::kMaxTpSeqs; ++n) {
            for (const bool v : {false, true}) two[n][v] = tp_pair(card, a, dr, n, v ? tower : 0);
            compare(t, 2, two[n][0], two[n][1], n, a, tower, tp_pos(n), name("tp", n).c_str());
          }
          // replica-tp: pair 0's first card holds the tower, pair 1 plans the text alone
          for (uint32_t n = 1; n <= 2 * runtime::SlotDims::kMaxTpSeqs; ++n) {
            const uint32_t each = cli::per_pair_requests(n, 2);
            const Plan pair0 = tp_pair(card, a, dr, each, cli::tower_bytes_on(0, tower));
            const Plan pair1 = tp_pair(card, a, dr, each, cli::tower_bytes_on(1, tower));
            compare(t, 3, two[each][0], pair0, each, a, tower, tp_pos(each), name("replica-tp pair 0 of", n).c_str());
            ++t.combos;
            CHECK(pair1.why == two[each][0].why && pair1.served() == two[each][0].served());
            if (pair0.why.empty() && pair1.why.empty() && memory_held(pair1, each, a))
              CHECK(pair0.served() < pair1.served());
          }
          if (!length.is_auto) continue;
          // the context at auto without the tower -> with it: one request, four on one card's pool, replica's card 0
          // against card 1 (one request each), tp one request and four
          std::printf("%-7s %-4s %-8s one card %6u -> %6u, 4 requests %7llu -> %7llu; replica card 0 %6u, card 1 "
                      "%6u; tp %6u -> %6u, 4 requests %7llu -> %7llu positions\n",
                      runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv), kProposer[proposer],
                      one[1][0].len, one[1][1].len, (unsigned long long)one[4][0].served(),
                      (unsigned long long)one[4][1].served(), one[1][1].len, one[1][0].len, two[1][0].len,
                      two[1][1].len, (unsigned long long)two[4][0].served(), (unsigned long long)two[4][1].served());
        }
    }
  // 7. what the loop above holds at b70-serve's defaults, at the flags it leaves out: an asked --prefill-chunk, a
  //    non-default --vision-max-pixels, tp on cards of unequal size
  {
    Totals x;
    for (const PrefillBackend backend : {PrefillBackend::L0, PrefillBackend::L0Int8})
      for (const int proposer : {0, 1})
        for (const cli::MaxLenArg& length : {cli::MaxLenArg{true, 0}, cli::MaxLenArg{false, 32768}}) {
          const Ask a{backend, backend == PrefillBackend::L0Int8 ? KvCache::Int8 : KvCache::Bf16, proposer, length};
          const size_t one_pos =
              position_bytes(d, a, runtime::pp_weights(d, model::WeightKind::Int8).total(), dr.of(a, false), false, 1);
          const size_t tp_pos = position_bytes(card, a, kTpWeights[0], dr.of(a, true), true, 1);
          const std::string what = std::string(runtime::prefill_backend_name(backend)) + " " + kProposer[proposer] +
                                   " --max-len " + (length.is_auto ? "auto" : "32768");
          for (const uint32_t asked : {runtime::prefill_chunk_cap_for(1024, d), runtime::prefill_chunk_cap_for(8192, d)}) {
            compare(x, 0, one_engine(d, a, dr, 1, 0, asked), one_engine(d, a, dr, 1, tower, asked), 1, a, tower,
                    one_pos, (what + ", --prefill-chunk " + std::to_string(asked)).c_str());
            compare(x, 2, tp_pair(card, a, dr, 1, 0, asked), tp_pair(card, a, dr, 1, tower, asked), 1, a, tower,
                    tp_pos, (what + ", tp, --prefill-chunk " + std::to_string(asked)).c_str());
          }
          for (const size_t v : towers) {
            compare(x, 0, one_engine(d, a, dr, 1, 0), one_engine(d, a, dr, 1, v), 1, a, v, one_pos,
                    (what + ", tower " + std::to_string(v) + " B").c_str());
            compare(x, 2, tp_pair(card, a, dr, 4, 0), tp_pair(card, a, dr, 4, v), 4, a, v,
                    position_bytes(card, a, kTpWeights[0], dr.of(a, true), true, 4),
                    (what + ", tp 4 requests, tower " + std::to_string(v) + " B").c_str());
          }
          for (const std::array<size_t, 2> cards :
               {std::array<size_t, 2>{kDevice - 4000000000ull, kDevice}, std::array<size_t, 2>{kDevice, kDevice - 4000000000ull}})
            for (const uint32_t n : {1u, 4u}) {
              const Plan without = tp_pair(card, a, dr, n, 0, 0, cards), with = tp_pair(card, a, dr, n, tower, 0, cards);
              CHECK(without.why.empty() && with.why.empty() && with.served() <= without.served());
              ++x.combos;
            }
        }
    std::printf("asked --prefill-chunk, --vision-max-pixels 1048576 / 16777216 (%zu / %zu B), unequal tp cards: %u "
                "combinations\n", towers[0], towers[1], x.combos);
    t.combos += x.combos;
  }
  std::filesystem::remove_all(dir);
  std::printf("the most context the tower takes at --max-len auto (positions; a pool's): one card %llu, replica's card "
              "0 %llu, tp %llu, replica-tp's pair 0 %llu; --max-len 262144 refused with the tower in %u combinations\n",
              (unsigned long long)t.most_lost[0], (unsigned long long)t.most_lost[1],
              (unsigned long long)t.most_lost[2], (unsigned long long)t.most_lost[3], t.refused_262144);
  std::printf("qwen_vision_plan_test OK (%u combinations)\n", t.combos);
  return 0;
}
