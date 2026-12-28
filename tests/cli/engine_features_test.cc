// What each engine adapter answers of the server's two interfaces and what each model has in each mode, checked where
// it compiles, so nothing is missing without a word. Host only: types are read, no engine is built.
//
//   1  Every virtual call of server::EngineIface and server::BatchEngineIface is answered by each adapter or named here
//      with the reason why the interface's default is right for it. A new call, or an adapter that starts to answer one
//      named here, does not compile until this file says so.
//   2  cli::ReplicaEngine (--parallel replica, replica-tp) answers every call, and gives its cards' answer: read from
//      two cards whose every answer differs from the interface's default.
//   3  The table: a row a feature, a column a mode and number of requests, for each model. Most cells are read from the
//      types that serve there; those b70-serve decides are written here ("said"). A cell that is "no" needs its reason,
//      a reason for a cell that is "yes" is out of date: neither compiles.
//
// It prints the table; `--tsv` prints one cell a line (model, feature, where, state, why) for a program to read.
#include <array>
#include <cstdint>
#include <cstdio>
#include <meta>
#include <print>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "check.h"
#include "cli/behind_rule.h"
#include "cli/cut_rule.h"
#include "cli/engine_calls.h"
#include "cli/muse_serve.h"
#include "cli/qwen4exp_slots.h"
#include "cli/replica_engine.h"
#include "kernels/dflash_dims.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/draft_pass.h"
#include "runtime/inkling2/inkling2_sizes.h"
#include "runtime/muse/muse_tp_engine.h"
#include "server/mock.h"

namespace {

using engine_calls::Left;
using engine_calls::overrides;
using engine_calls::problem;
using server::BatchEngineIface;
using server::EngineIface;
namespace q4 = runtime::qwen4exp;
namespace ink = runtime::inkling2;
namespace mu = runtime::muse;
template <class E>
using Pipeline = cli::pp::PipelineEngineAdapterT<E>;
template <class E>
using Inkling = cli::inkling2::Inkling2EngineAdapterT<E>;
template <class E>
using Muse = cli::muse::MuseEngineAdapterT<E>;

using Lefts = std::vector<Left>;
consteval Lefts operator+(Lefts a, const Lefts& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// ---- 1: the calls ----------------------------------------------------------------------------------------------------

constexpr std::string_view kNoPlanChange = "nothing of its load plan changes while it runs: reset() is the loaded state";
constexpr std::string_view kNoHead = "the model has no MTP head, and lookup runs inside its drafter (step_drafts_or_many)";

constexpr std::string_view kNoPromptMove = "in-place prompt KV moves are specific to the Qwen3 full-attention engine";
consteval Lefts fixed_calls() {
  return {{"move_prompt_kv", kNoPromptMove}, {"interleave_rows", "the engine chooses its own prefill cuts"}};
}
consteval Lefts single_shadow() {
  constexpr std::string_view one = "no layer slicing or multi-snapshot prefill on this engine";
  return {{"snap_limit", one}, {"layer_sliced", one}, {"set_prefill_yield", one}, {"snap_view_at", one},
          {"df_window", one}, {"df_staging_cap", one}};
}

consteval Lefts qwen38_left() {
  return {{"move_prompt_kv", kNoPromptMove}, {"reset_to_load", kNoPlanChange},
          {"state_lost", "one card: no other card waits for its part"},
          {"lookup_policy", "the policy's own bars were measured on this engine"},
          {"round_cost", "its lookup verifies run as the policy proposes them, unpriced"},
          {"verify_cost", "its lookup verifies run as the policy proposes them, unpriced"}};
}
consteval Lefts pipeline_left() {
  return {{"move_prompt_kv", kNoPromptMove}, {"lookup_deep_k", "its longest verify list has 16 rows (lookup_wide_k)"}};
}
consteval Lefts no_head_left() {
  return {{"move_prompt_kv", kNoPromptMove}, {"reset_to_load", kNoPlanChange}, {"chooses_drafts", kNoHead}, {"step_chosen", kNoHead}, {"verify_k", kNoHead},
          {"step_drafts", kNoHead},         {"mtp_lookup", kNoHead},     {"step_drafts_or_chosen", kNoHead},
          {"lookup_wide_k", kNoHead},       {"lookup_deep_k", kNoHead},  {"lookup_policy", kNoHead},
          {"round_cost", kNoHead},          {"verify_cost", kNoHead},    {"lookup_cap", kNoHead},
          {"step_drafts_or_confirmed", kNoHead}};
}
consteval Lefts inkling_left() {
  return no_head_left() + Lefts{{"drafts_deepest", "its draft pass stops at the K asked: the walk's own confidence cuts it"}};
}
consteval Lefts muse_left() {
  constexpr std::string_view marker = "its format opens a tool call with no marker token to ban";
  constexpr std::string_view alone = "asked only behind cli::ReplicaEngine, which Muse is not served through";
  return no_head_left() + Lefts{{"redraws_banned", marker}, {"redraw_banned", marker},
                                {"snap_beside", alone},     {"snap_beside_wait", alone},
                                {"snap_beside_done", alone}};
}

consteval Lefts one_device() {
  constexpr std::string_view why = "one device: every request shares its calls, its steps and its pool";
  Lefts out;
  for (std::string_view call : {"overlaps_prefill", "prefill_begin", "prefill_ready", "prefill_end", "card_of",
                                "card_row_budget", "steps_per_card", "set_step_done", "step_spec_begin", "step_ready",
                                "step_spec_end", "card_pages_free", "card_pool_pages", "pool_shared", "pool_group", "pairs"})
    out.push_back({call, why});
  return out;
}
consteval Lefts slots_left() {
  return one_device() + fixed_calls() + Lefts{{"cut_rows", "its prompt calls are cut by their measured cost (pass_rows, stall_factor)"},
                              {"pool_lender", "the engines whose pool grows (Qwen4's) grow into the expert cache"}};
}
consteval Lefts muse_slots_left() {
  constexpr std::string_view one = "a prompt call is one pass, cut to cut_rows() beside running answers";
  constexpr std::string_view marker = "its format opens a tool call with no marker token to ban";
  constexpr std::string_view look = "its steps of several requests check no copies from the prompt";
  constexpr std::string_view priced = "row_budget() gives a step its rows, and step_spec's round planner prices each request's drafts";
  return one_device() + fixed_calls() + single_shadow() +
         Lefts{{"passes", one},           {"one_pass", one},        {"stall_factor", one},  {"equal_calls", one},
               {"set_pass_cap", one},     {"redraws_banned", marker},
               {"redraw_banned", marker}, {"verify_k", look},       {"lookup_wide_k", look},
               {"lookup_deep_k", look},   {"mtp_lookup", kNoHead},  {"chooses_drafts", kNoHead},
               {"lookup_policy", kNoHead}, {"round_cost", kNoHead},  {"verify_cost", kNoHead},
               {"row_cost", priced},      {"prices_alone", priced}, {"drafts_in_full", priced}};
}
consteval Lefts replica_left() {
  return fixed_calls() + single_shadow() + Lefts{{"row_budget", "each card steps on its own: card_row_budget() gives a card's"},
          {"walks_on", "its prompt calls run beside the scheduler's thread, which stores the snapshots"}};
}

// a problem's text is the message
#define ANSWERS(Iface, left, ...) \
  static_assert(problem<__VA_ARGS__, Iface>(left).empty(), problem<__VA_ARGS__, Iface>(left))
ANSWERS(EngineIface, qwen38_left(), EngineAdapter);
ANSWERS(EngineIface, pipeline_left(), Pipeline<runtime::TpEngine>);
ANSWERS(EngineIface, pipeline_left(), Pipeline<q4::Qwen4ExpEngine>);
ANSWERS(EngineIface, pipeline_left(), Pipeline<q4::Qwen4ExpTpEngine>);
ANSWERS(EngineIface, inkling_left(), Inkling<ink::Engine>);
ANSWERS(EngineIface, inkling_left(), Inkling<ink::TpEngine>);
ANSWERS(EngineIface, muse_left(), Muse<mu::MuseEngine>);
ANSWERS(EngineIface, muse_left(), Muse<mu::MuseTpEngine>);
ANSWERS(BatchEngineIface, slots_left(), cli::SlotsEngineT<runtime::Engine>);
ANSWERS(BatchEngineIface, slots_left(), cli::SlotsEngineT<runtime::TpEngine>);
ANSWERS(BatchEngineIface, slots_left(), cli::SlotsEngineT<q4::Qwen4ExpEngine>);
ANSWERS(BatchEngineIface, slots_left(), cli::SlotsEngineT<q4::Qwen4ExpTpEngine>);
ANSWERS(BatchEngineIface, slots_left(), cli::SlotsEngineT<ink::Engine>);
ANSWERS(BatchEngineIface, slots_left(), cli::SlotsEngineT<ink::TpEngine>);
ANSWERS(BatchEngineIface, muse_slots_left(), cli::muse::MuseSlotsEngineT<mu::MuseEngine>);
ANSWERS(BatchEngineIface, muse_slots_left(), cli::muse::MuseSlotsEngineT<mu::MuseTpEngine>);
ANSWERS(BatchEngineIface, replica_left(), cli::ReplicaEngine);
#undef ANSWERS

// ---- 2: ReplicaEngine gives its cards' answers -------------------------------------------------------------------------

// A card of two requests whose every answer differs from the interface's default.
struct Loud : MockBatchEngine {
  Loud() : MockBatchEngine(2, 8192) { blk = 512; }
  uint32_t slot_max_len(uint32_t s) override { return 4096 + s; }
  bool pass_snaps() override { return true; }
  uint32_t pass_rows() override { return 1024; }
  uint32_t cut_rows() override { return 320; }
  uint32_t passes() override { return 2; }
  bool one_pass(uint32_t) override { return true; }
  uint32_t min_pass_rows() override { return 640; }
  double stall_factor() override { return 7.5; }
  bool equal_calls() override { return true; }
  uint32_t spec_k() override { return 7; }
  uint32_t verify_k() override { return 5; }
  bool drafts_deepest() override { return true; }
  bool mtp_lookup() override { return true; }
  uint32_t dflash_window() override { return 48; }
  uint32_t drafter_ring() override { return 56; }
  uint32_t lookup_wide_k(uint32_t s) override { return 15 + s; }
  uint32_t lookup_deep_k(uint32_t s) override { return 31 + s; }
  bool chooses_drafts() override { return true; }
  bool redraws_banned() override { return true; }
  uint32_t pages_held(uint32_t s) override { return 3 + s; }
  uint32_t pages_in_last(uint32_t s) override { return 1 + s; }
  bool take_pages(uint32_t, uint32_t) override { return false; }
  bool keep_pages(uint32_t, uint32_t) override { return true; }
  bool borrow_pages(uint32_t) override { return true; }
  bool give_back_pages(uint32_t) override { return true; }
  uint32_t pages_borrowed(uint32_t) override { return 9; }
  uint32_t kv_pool_ceiling(uint32_t) override { return 77; }
  const char* pool_lender() override { return "a shelf"; }
  bool share_page(uint32_t, uint32_t, uint32_t) override { return true; }
  uint32_t restore_grid() override { return 64; }
  uint64_t kv_form() override { return 3; }
  uint64_t drafter_key() override { return 11; }
  bool snap_beside(bool) override { return true; }
  bool state_lost(uint32_t) override { return true; }
  bool prices_alone(uint32_t s, uint32_t) override { return s == 1; }
  bool drafts_in_full(uint32_t s, uint32_t) override { return s == 1; }
  size_t head_bytes() override { return 12; }
  void lookup_policy(uint32_t s, server::LookupInDFlashOptions& o) override { o.wide_keep = 5 + s; }
  double round_cost(uint32_t s, uint32_t, uint32_t) override { return 2.5 + s; }
  double verify_cost(uint32_t s, uint32_t, uint32_t) override { return 3.5 + s; }
};
// The interface's defaults: the pure calls alone answered.
struct Defaults : BatchEngineIface {
  uint32_t slots() override { return 2; }
  uint32_t max_len() override { return 1; }
  uint32_t pos(uint32_t) override { return 0; }
  void reset(uint32_t) override {}
  void prefill(const std::vector<Chunk>&) override {}
  std::vector<uint32_t> step_batch(const std::vector<Row>&) override { return {}; }
};
// The calls about the cards themselves, whose answers are ReplicaEngine's own.
constexpr std::array kItsOwn = {"slots", "max_len", "pos", "card_of", "overlaps_prefill", "steps_per_card",
                                "step_ready", "prefill_ready", "prefill_cut", "snap_beside_done", "row_budget",
                                "card_row_budget", "kv_pool_pages", "pages_free", "card_pages_free", "card_pool_pages",
                                "pool_shared", "pool_group", "pairs", "walks_on", "snap_limit", "interleave_rows",
                                "layer_sliced", "df_window", "df_staging_cap"};
constexpr std::array kPerSlot = {"slot_max_len", "lookup_wide_k", "lookup_deep_k", "pages_held", "pages_in_last",
                                 "take_pages", "keep_pages", "share_page", "state_lost", "prices_alone", "drafts_in_full", "round_cost",
                                 "verify_cost"};

// the answer to a call that takes numbers only, its first argument `a`; calls that take anything else: not asked
template <class Pmf>
auto ask(BatchEngineIface& e, Pmf call, uint32_t a, uint32_t from) {
  if constexpr (requires { (e.*call)(); }) return (e.*call)();
  else if constexpr (requires { (e.*call)(a); }) return (e.*call)(a);
  else if constexpr (requires { (e.*call)(a, 0u); }) return (e.*call)(a, 0u);
  else if constexpr (requires { (e.*call)(a, 0u, from); }) return (e.*call)(a, 0u, from);
}

void test_replica_passes_on() {
  Loud a, b;
  Defaults silent;
  cli::ReplicaEngine both({{nullptr, 1024, &a}, {nullptr, 1024, &b}}, /*hooked=*/false, /*wide_stride=*/true);
  size_t asked = 0;
  template for (constexpr std::meta::info f : std::define_static_array(engine_calls::of(^^server::BatchEngineIface))) {
    constexpr std::string_view name = std::define_static_string(std::meta::identifier_of(f));
    constexpr bool own = std::ranges::contains(kItsOwn, name), slot = std::ranges::contains(kPerSlot, name);
    using R = decltype(ask(both, &[:f:], 0u, 0u));
    if constexpr (!own && (std::is_arithmetic_v<R> || std::is_same_v<R, const char*>)) {
      // card 1's second request, the scheduler's slot 3
      const auto got = ask(both, &[:f:], slot ? 3u : 1u, 2u), card = ask(b, &[:f:], 1u, 0u);
      const auto text = [](const R& v) { return std::format("{}", v); };
      if (text(got) != text(card)) std::println(stderr, "ReplicaEngine::{}: {}, its card says {}", name, got, card);
      CHECK(text(got) == text(card));
      std::string otherwise = "throws";
      try {
        otherwise = text(ask(silent, &[:f:], 1u, 0u));
      } catch (const std::logic_error&) {
      }
      if (otherwise == text(card)) std::println(stderr, "{}: the test's card gives the interface's default", name);
      CHECK(otherwise != text(card));
      ++asked;
    }
  }
  CHECK(both.row_cost({2, 3}, {1, 1}) == b.row_cost({0, 1}, {1, 1}));
  server::LookupInDFlashOptions bars;
  both.lookup_policy(3, bars);
  CHECK_EQ(bars.wide_keep, 6u);
  std::println("ReplicaEngine gives its cards' answer to {} calls, none of them the interface's default", asked);
}

// ---- 3: the features ----------------------------------------------------------------------------------------------------

enum Where : uint32_t { k1One, k1Many, kTpOne, kTpMany, kReplica, kReplicaTp };
constexpr std::array<std::string_view, 6> kWhere = {"one card, 1", "one card, several", "tp, 1", "tp, several",
                                                    "replica",     "replica-tp"};
constexpr uint32_t bit(auto... w) { return ((1u << w) | ...); }
constexpr uint32_t kSeveral = bit(k1Many, kTpMany, kReplica, kReplicaTp), kOne = bit(k1One, kTpOne), kAll = 63,
                   kOnTp = bit(kTpMany, kReplicaTp), kPairWhere = bit(kTpOne, kTpMany, kReplicaTp),
                   kCard = bit(k1Many, kReplica);

// The most requests one draft pass holds (runtime/draft_pass.h), from a model's table of lists at its most requests.
namespace rd = runtime::dflash;
namespace kd = kernels::dflash;
constexpr uint32_t kHidden = 5120;   // a drafter's hidden size other than Flash-Next's, the one that changes the answer
consteval uint32_t pass_holds(rd::DraftSplit split, uint32_t requests, uint32_t draft_rows, uint32_t hidden,
                              bool every = false, bool most = false) {
  return runtime::draft_pass_holds(
      rd::draft_table(split, split == rd::DraftSplit::Whole ? 1 : 2, requests, draft_rows, hidden, every, most));
}

struct Qwen4 {
  static constexpr std::string_view name = "Qwen4-35B-A3B";
  using E1 = q4::Qwen4ExpEngine;
  using E2 = q4::Qwen4ExpTpEngine;
  using S1 = cli::SlotsEngineT<E1>;
  using S2 = cli::SlotsEngineT<E2>;
  static constexpr bool head = true;
  static constexpr uint32_t most = q4::kMaxSeqsCard, most_tp = q4::kMaxSeqs;
  static constexpr cli::BehindRule behind = cli::kBehindQwen4;
  // its drafter's scratch holds eight blocks past four requests: whole on one card, layers and head on two
  static constexpr uint32_t pass = pass_holds(rd::DraftSplit::Whole, most, kd::kSeqsRowsWide, kHidden),
                            pass_tp = pass_holds(rd::DraftSplit::LayersHead, most_tp, kd::kSeqsRowsWide, kHidden);
  static constexpr cli::CutRule cut = cli::kCutQwen4;
};
struct FlashNext : Qwen4 {
  static constexpr std::string_view name = "Qwen3.8-Flash-Next";
  static constexpr cli::BehindRule behind = cli::kBehindFlashNext;
  static constexpr uint32_t pass_tp =
      pass_holds(rd::DraftSplit::LayersHead, most_tp, kd::kSeqsRowsWide, kd::kFlashNextHidden);
  static constexpr cli::CutRule cut = cli::kCutFlashNext;
};
struct Qwen38 {
  static constexpr std::string_view name = "Qwen3.8-27B";
  using E1 = runtime::Engine;
  using E2 = runtime::TpEngine;
  using S1 = cli::SlotsEngineT<E1>;
  using S2 = cli::SlotsEngineT<E2>;
  static constexpr bool head = true;
  static constexpr uint32_t most = runtime::SlotDims::kMaxSeqs, most_tp = runtime::SlotDims::kMaxTpSeqs;
  static constexpr cli::BehindRule behind = cli::kBehindQwen38;
  // whole on one card on a scratch of four blocks; a half on each of two, with the lists over every request, which are
  // taken where the build holds their attention part (a pass a group of four where not): eight requests' blocks, and
  // sixteen's where the host walks the rows
  static constexpr uint32_t pass = pass_holds(rd::DraftSplit::Whole, most, kd::kSeqsRows, kHidden),
                            pass_tp = pass_holds(rd::DraftSplit::Halves, most_tp, kd::kSeqsRows, kHidden, true, true);
};
struct Inkling2 {
  static constexpr std::string_view name = "Inkling 2 Mini";
  using E1 = ink::Engine;
  using E2 = ink::TpEngine;
  using S1 = cli::SlotsEngineT<E1>;
  using S2 = cli::SlotsEngineT<E2>;
  static constexpr bool head = false;
  static constexpr uint32_t most = ink::kMaxSeqs, most_tp = ink::kMaxTpSeqs;
  static constexpr cli::BehindRule behind = cli::kBehindInkling2;
  static constexpr uint32_t pass = runtime::draft_pass_holds(ink::draft_table(1, most)),
                            pass_tp = runtime::draft_pass_holds(ink::draft_table(2, most_tp));
};
struct Muse15 {
  static constexpr std::string_view name = "Muse Glimmer 1.5";
  using E1 = mu::MuseEngine;
  using E2 = mu::MuseTpEngine;
  using S1 = cli::muse::MuseSlotsEngineT<E1>;
  using S2 = cli::muse::MuseSlotsEngineT<E2>;
  static constexpr bool head = false;
  static constexpr uint32_t most = mu::kMaxSeqs, most_tp = mu::kMaxTpSeqs;
  static constexpr cli::BehindRule behind = cli::kBehindMuse15;
  // with the lists of 16 and 32 rows, each taken where the build holds its kernels
  static constexpr uint32_t pass = runtime::draft_pass_holds(mu::draft_table(1, most, true, true)),
                            pass_tp = runtime::draft_pass_holds(mu::draft_table(2, most_tp, true, true, true));
};

// What serves model M at W.
template <class M_, Where W>
struct Served {
  using M = M_;
  static constexpr bool one = (bit(W) & kOne) != 0, tp = W == kTpOne || W == kTpMany || W == kReplicaTp,
                        replica = W == kReplica || W == kReplicaTp;
  using E = std::conditional_t<tp, typename M::E2, typename M::E1>;
  using S = std::conditional_t<tp, typename M::S2, typename M::S1>;
  // the slots' adapter answers the call, and ReplicaEngine passes it on where it stands between
  static consteval bool answers(std::string_view call) {
    return overrides<S, BatchEngineIface>(call) && (!replica || overrides<cli::ReplicaEngine, BatchEngineIface>(call));
  }
};

// A cell: does not apply, no, yes, or how many; kSaid: written below, decided where no type shows it.
constexpr int kNa = -1, kSaid = -2;
// clang-format off
#define FEATURE(id, text) struct id { static constexpr std::string_view name = text; template <class V> static consteval int at()
#define END_FEATURE }
FEATURE(Requests, "requests at once") {
  return V::one ? kNa : int((V::tp ? V::M::most_tp : V::M::most) * (V::replica ? 2 : 1));
} END_FEATURE;
FEATURE(Pool, "requests share one KV pool") {
  return V::one ? kNa : V::answers("kv_pool_pages") && requires(typename V::E& e) { e.kv_pool_pages(); };
} END_FEATURE;
FEATURE(Grows, "the pool grows into other memory") {
  return V::one ? kNa : V::answers("borrow_pages") && requires(typename V::E& e) { e.borrow_pages(); };
} END_FEATURE;
FEATURE(Shares, "running requests share the KV of a common start") {
  return V::one ? kNa : V::answers("share_page");
} END_FEATURE;
FEATURE(Cache, "prefix cache") { return V::answers("save_state") && V::answers("load_kv"); } END_FEATURE;
FEATURE(Keyed, "prefix cache on disk tied to the drafter") { return V::answers("drafter_key"); } END_FEATURE;
FEATURE(Whole, "a repeated prompt needs no prompt pass") { return V::answers("head_bytes"); } END_FEATURE;
FEATURE(EndBeside, "a request's end is stored beside the next steps") {
  return V::one ? kNa : V::answers("snap_beside");
} END_FEATURE;
FEATURE(System, "restore point after the system prompt") { return kSaid; } END_FEATURE;
FEATURE(Packed, "prompts share a pass") { return V::one ? kNa : V::answers("pass_rows"); } END_FEATURE;
FEATURE(InPass, "a restore point inside a pass") {
  if constexpr (V::one) return kNa;
  else if constexpr (requires { V::S::kSnaps; }) return V::S::kSnaps && V::answers("pass_snaps") && V::answers("snap_view");
  else return V::answers("pass_snaps") && V::answers("snap_view");
} END_FEATURE;
FEATURE(OneCall, "a long prompt nobody waits behind is read in one call") {
  if constexpr (!V::tp) return kNa;   // one card's chunks are one after another in any case
  else if constexpr (requires { V::S::kWalks; }) return V::S::kWalks && !V::replica;
  else return overrides<typename V::S, BatchEngineIface>("walks_on") && !V::replica;
} END_FEATURE;
FEATURE(Short, "prompt calls kept short beside running answers") {
  return V::one ? kNa : V::answers("cut_rows") || (V::answers("pass_rows") && V::answers("stall_factor"));
} END_FEATURE;
FEATURE(Images, "images") { return V::answers("set_media") && requires(typename V::E& e) { e.set_media({}); }; } END_FEATURE;
FEATURE(Drafts, "DFlash 2 drafts") { return V::answers("step_spec") && V::answers("spec_k"); } END_FEATURE;
FEATURE(Behind, "the next round's drafts wait on the cards behind the verify") {
  if (V::one) return kNa;   // at every number of requests, or up to how many
  const cli::BehindRule::Requests r = V::tp ? V::M::behind.two_cards : V::M::behind.one_card;
  return r.has(2) && r.has(V::tp ? V::M::most_tp : V::M::most) ? 1 : int(r.most);
} END_FEATURE;
FEATURE(DraftPass, "requests one draft pass holds") {
  return V::one ? kNa : int(V::tp ? V::M::pass_tp : V::M::pass);
} END_FEATURE;
FEATURE(Copies, "copies from the prompt beside DFlash 2") { return kSaid; } END_FEATURE;
FEATURE(Cut, "unlikely drafts are not verified") {
  if constexpr (requires { V::M::cut; }) {   // at every number of requests, or up to how many
    const cli::CutRule::Mode r = V::tp ? V::M::cut.two_cards : V::M::cut.one_card;
    return V::one ? int(r.lone) : r.most >= (V::tp ? V::M::most_tp : V::M::most) ? 1 : int(r.most);
  }
  return kSaid;
} END_FEATURE;
FEATURE(Priced, "drafts dealt by the step's cost") { return V::one ? kNa : V::answers("row_cost"); } END_FEATURE;
FEATURE(HeadRows, "MTP: requests share a draft pass") {
  if constexpr (V::one || !V::M::head) return kNa;
  else return cli::SlotsTraits<typename V::E>::kMtp;
} END_FEATURE;
FEATURE(HeadWide, "MTP: copies verified 16 rows or more at once") {
  if constexpr (!V::M::head) return kNa;
  else return kSaid;
} END_FEATURE;
FEATURE(Redraw, "a banned token is redrawn before it is sent") { return V::answers("redraws_banned"); } END_FEATURE;
FEATURE(Reset, "/v1/control/reset gives the loaded state") { return V::answers("reset_to_load"); } END_FEATURE;
FEATURE(Again, "a request whose other card came too late is computed again") {
  return V::tp ? V::answers("state_lost") : kNa;
} END_FEATURE;
FEATURE(Reconfigure, "/v1/control/reconfigure switches drafting") { return kSaid; } END_FEATURE;
// clang-format on
#undef FEATURE
#undef END_FEATURE

// Whether `n` is the whole feature: 8 requests a card.
template <class F, class V>
consteval bool whole(int n) {
  if constexpr (std::is_same_v<F, Requests>) return n >= (V::tp ? 16 : 8) * (V::replica ? 2 : 1);
  if constexpr (std::is_same_v<F, Behind> || std::is_same_v<F, Cut>) return n == 1;
  if constexpr (std::is_same_v<F, DraftPass>) return n >= 8;
  return n != 0;
}

struct Note {
  std::string_view feature, model;   // model empty: every one
  uint32_t where;                    // bit() of the columns
  bool yes;                          // a said cell's answer; false: why a cell is no
  std::string_view why;
};
struct Refused {
  std::string_view model;
  uint32_t where;
  std::string_view why;
};
constexpr std::array kRefused = {
    Refused{FlashNext::name, bit(k1One, k1Many, kReplica),
            "one card keeps 28.3 GB of its weights, 39 GB more wait in host memory: the card is lost right after the load"},
    Refused{Muse15::name, bit(kReplica, kReplicaTp), "refused at the start: not built"},
};
constexpr std::string_view kTail =
    "the up to 71 ids after the point are a call of their own (Qwen4's prompt of 65 to 192 ids: 79.7 ms so, 49.7 in one)";
constexpr std::string_view kPairs =
    "its prompt pass waits for both cards behind every pair of chunks: a call's end costs nothing more there";
constexpr std::string_view kNothingToLend = "all its weights stay on the cards: no memory a pool could take";
constexpr std::array kNotes = {
    Note{Grows::name, Qwen38::name, kSeveral, false, kNothingToLend},
    Note{Grows::name, Inkling2::name, kSeveral, false, kNothingToLend},
    Note{System::name, Qwen4::name, kAll, true, ""},
    Note{System::name, FlashNext::name, kAll, true, ""},
    Note{System::name, Qwen38::name, kAll, true, ""},
    Note{System::name, Inkling2::name, kAll, true, ""},
    Note{System::name, Muse15::name, kAll, false, "the end of its system turn is not searched for: new chats read theirs again"},
    Note{InPass::name, Inkling2::name, kSeveral, false, kTail},
    Note{OneCall::name, Qwen4::name, kPairWhere, false, kPairs},
    Note{OneCall::name, FlashNext::name, kPairWhere, false, kPairs},
    Note{OneCall::name, Qwen38::name, kPairWhere, false, kPairs},
    Note{OneCall::name, Inkling2::name, bit(kReplicaTp), false,
         "a pair's prompt calls run beside the scheduler's thread, which stores the snapshots on the way"},
    Note{Behind::name, Qwen4::name, kOnTp, false, "from 9 requests on: 0.7 % faster with 16, level with 8 and 2"},
    Note{Behind::name, Qwen38::name, kOnTp, false, "off: as fast without, with 8 and with 2 requests"},
    Note{Behind::name, Inkling2::name, kCard, false, "up to 4 requests: 1.0 % faster with 4, 0.8 % with 2, 0.8 % slower with 8"},
    Note{Behind::name, Inkling2::name, kOnTp, false, "up to 8 requests: a step of more drafts nothing, one draft pass holds four of them"},
    Note{DraftPass::name, Inkling2::name, kSeveral, false,
         "4: its drafter reads whole blocks of 8 rows, four a list, so five to eight draft in two passes; eight blocks cut to the drafts a step verifies fit one list and write 3.1 % slower with 8 requests on one card (0.76 drafts kept a round against 0.83)"},
    Note{Copies::name, Qwen4::name, kAll, true, ""},
    Note{Copies::name, FlashNext::name, kAll, true, ""},
    Note{Copies::name, Qwen38::name, kOne, true, ""},
    Note{Copies::name, Qwen38::name, kSeveral, false, "not built: worth 8 to 13 % on copies with 8 and 16 requests on Qwen4-35B-A3B"},
    Note{Copies::name, Inkling2::name, kAll, true, ""},
    Note{Copies::name, Muse15::name, kOne, true, ""},
    Note{Copies::name, Muse15::name, kSeveral, false, "not built: worth 8 to 13 % on copies with 8 and 16 requests on Qwen4-35B-A3B"},
    Note{Cut::name, Qwen38::name, kAll, true, ""},
    Note{Cut::name, Inkling2::name, kOne, true, ""},
    Note{Cut::name, Inkling2::name, kSeveral, false, "its steps of several requests verify the drafts they were dealt"},
    Note{Cut::name, Muse15::name, kAll, true, ""},
    Note{Priced::name, Muse15::name, kSeveral, false, "even shares by row_budget() go to the draft pass; the round planner then prices what is verified, chains and trees"},
    Note{HeadRows::name, Qwen4::name, kOnTp, false, "on two cards each request's head drafts in a pass of its own"},
    Note{HeadRows::name, FlashNext::name, kOnTp, false, "on two cards each request's head drafts in a pass of its own"},
    Note{HeadWide::name, Qwen4::name, bit(k1One), true, ""},
    Note{HeadWide::name, Qwen4::name, bit(kTpOne), false, "a long prompt after its 16-row list lost card 0, 3 of 3 runs"},
    Note{HeadWide::name, FlashNext::name, bit(kTpOne), true, ""},
    Note{HeadWide::name, Qwen38::name, bit(k1One), true, ""},
    Note{HeadWide::name, Qwen38::name, bit(kTpOne), false, "its verify lists on two cards end at 8 rows for one request"},
    Note{HeadWide::name, "", kSeveral, false, "a step of several requests holds a copy's verify to the request's K"},
    Note{Redraw::name, Muse15::name, kAll, false, "its format opens a tool call with no marker token to ban"},
    Note{Reconfigure::name, Qwen4::name, kAll, true, ""},
    Note{Reconfigure::name, FlashNext::name, kAll, true, ""},
    Note{Reconfigure::name, Qwen38::name, kAll, true, ""},
    Note{Reconfigure::name, Inkling2::name, kAll, true, ""},
    Note{Reconfigure::name, Muse15::name, kAll, false, "not built: a restart with --spec off takes 10 to 20 s"},
};

struct Cell {
  int n = 0;
  bool whole = false, said = false, refused = false;
  const char* why = "";
};
consteval bool speaks_of(const Note& n, std::string_view feature, std::string_view model, uint32_t w) {
  return n.feature == feature && (n.model.empty() || n.model == model) && (n.where >> w & 1) != 0;
}
// A cell and, in `wrong`, what is missing or out of date about it.
template <class F, class M, Where W>
consteval Cell cell(std::string* wrong = nullptr) {
  using V = Served<M, W>;
  const std::string here = std::string(M::name) + ", " + std::string(kWhere[W]) + ", '" + std::string(F::name) + "': ";
  const auto say = [&](std::string_view what) {
    if (wrong) *wrong += here + std::string(what) + "; ";
  };
  for (const Refused& r : kRefused)
    if (r.model == M::name && (r.where >> W & 1)) return {0, false, false, true, std::define_static_string(r.why)};
  const Note* note = nullptr;
  for (const Note& n : kNotes)
    if (speaks_of(n, F::name, M::name, W)) {
      if (note) say("two notes");
      note = &n;
    }
  const int n = F::template at<V>();
  Cell c{n, whole<F, V>(n), false, false, ""};
  if (n == kNa) {
    if (note && !note->model.empty()) say("a note where the feature does not apply");
    return c;
  }
  if (n == kSaid) {
    if (!note) say("empty: yes, or no with its reason");
    c = {note && note->yes, note && note->yes, true, false, ""};
  } else if (note && c.whole) {
    say("a reason, but the code has it");
  }
  if (!c.whole) {
    if (!note || note->why.empty()) say("no, without a reason");
    else c.why = std::define_static_string(note->why);
  }
  return c;
}

template <class... T>
struct Types {};
using Features = Types<Requests, Pool, Grows, Shares, Cache, Keyed, Whole, EndBeside, System, Packed, InPass, OneCall, Short,
                       Images, Drafts, Behind, DraftPass, Copies, Cut, Priced, HeadRows, HeadWide, Redraw, Reset, Again, Reconfigure>;
using Models = Types<Qwen4, FlashNext, Qwen38, Inkling2, Muse15>;

template <class F, class M>
consteval std::array<Cell, 6> row(std::string* wrong = nullptr) {
  return {cell<F, M, k1One>(wrong),  cell<F, M, k1Many>(wrong),   cell<F, M, kTpOne>(wrong),
          cell<F, M, kTpMany>(wrong), cell<F, M, kReplica>(wrong), cell<F, M, kReplicaTp>(wrong)};
}
template <class M, class... F>
consteval void rows_of(Types<F...>, std::string* wrong) {
  ((void)row<F, M>(wrong), ...);
}
template <class... M>
consteval std::string_view table_problem(Types<M...>) {
  std::string wrong;
  (rows_of<M>(Features{}, &wrong), ...);
  return std::define_static_string(wrong);
}
static_assert(table_problem(Models{}).empty(), table_problem(Models{}));

std::string text(const Cell& c) {
  if (c.n == kNa) return "-";
  if (c.refused) return "refused";
  if (c.n > 1) return std::to_string(c.n);
  return c.whole ? "yes" : "no";
}

template <class M, class F>
void print_row(bool tsv, std::vector<std::string>& why) {
  static constexpr std::array<Cell, 6> cells = row<F, M>();
  if (!tsv) std::print("| {}{} |", F::name, cells[k1One].said || cells[kTpOne].said ? " *" : "");
  for (uint32_t w = 0; w < cells.size(); ++w) {
    const Cell& c = cells[w];
    if (tsv) {
      std::println("{}\t{}\t{}\t{}\t{}", M::name, F::name, kWhere[w], text(c), c.why);
      continue;
    }
    std::print(" {} |", text(c));
    const std::string line = std::format("{}: {}", c.refused ? kWhere[w] : F::name, c.why);
    if (*c.why != '\0' && !std::ranges::contains(why, line)) why.push_back(line);
  }
  if (!tsv) std::println("");
}
template <class M, class... F>
void print_model(bool tsv, Types<F...>) {
  std::vector<std::string> why;
  if (!tsv) std::println("\n{}\n\n| | {} | {} | {} | {} | {} | {} |\n|---|---|---|---|---|---|---|", M::name, kWhere[0],
                         kWhere[1], kWhere[2], kWhere[3], kWhere[4], kWhere[5]);
  (print_row<M, F>(tsv, why), ...);
  if (!tsv) std::println("");
  for (const std::string& w : why) std::println("- {}", w);
}
template <class... M>
void print_table(bool tsv, Types<M...>) {
  (print_model<M>(tsv, Features{}), ...);
}

}  // namespace

int main(int argc, char** argv) {
  const bool tsv = argc > 1 && std::string_view(argv[1]) == "--tsv";
  if (!tsv) test_replica_passes_on();
  print_table(tsv, Models{});
  if (!tsv) std::println("\n-: does not apply. *: b70-serve decides it, written in the test; every other row is read from the code");
  return 0;
}
