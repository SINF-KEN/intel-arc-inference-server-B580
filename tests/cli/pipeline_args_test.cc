// the --parallel flag (cli/pipeline_args.h) on the host - the parse and every refusal that needs no device. The CLI's
// own registrations (cli_reject_pipeline_*, cli_reject_serve_pp_*) drive the shipped binaries; this is the same logic
// without them. The served name (cli/served_name.h), the --spec rule (cli/spec_args.h) and the hardware gate's rule
// (cli/hardware_check.h, on made-up driver reports) are checked here too, and --parallel auto's choice for every model
// (cli/parallel_auto.h).
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

#include "check.h"
#include "cli/hardware_check.h"
#include "cli/parallel_auto.h"
#include "cli/pipeline_args.h"
#include "cli/served_name.h"
#include "cli/spec_args.h"

namespace {

// The message of the runtime_error `f` throws ("" when it does not throw).
std::string message(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}
bool says(const std::function<void()>& f, const char* what) {
  const std::string m = message(f);
  if (m.find(what) == std::string::npos) {
    std::fprintf(stderr, "expected a refusal containing '%s', got '%s'\n", what, m.c_str());
    return false;
  }
  return true;
}

void check_parse() {
  cli::PipelineArgs p;
  CHECK(p.mode == cli::Parallel::Auto && !p.given());
  // the names of pipeline parallel are refused, with the modes there are
  CHECK(says([&] { cli::parse_parallel("pp", p); }, "--parallel pp is not supported - use tp, replica or replica-tp"));
  CHECK(says([&] { cli::parse_parallel("replica-pp", p); }, "--parallel replica-pp is not supported"));
  cli::parse_parallel("1", p);
  CHECK(p.mode == cli::Parallel::One && p.given());
  cli::parse_parallel("auto", p);
  CHECK(p.mode == cli::Parallel::Auto && !p.given());
  cli::parse_parallel("tp", p);
  CHECK(p.mode == cli::Parallel::Tp && p.tp() && !p.replica() && p.given());
  cli::check_tp(p, {});   // plain decode: nothing to refuse
  CHECK(says([&] { cli::check_tp(p, {true, false}); }, "b70-decode --parallel tp drafts with the MTP head only"));
  CHECK(says([&] { cli::check_tp(p, {false, true}); }, "it has no --parallel tp"));
  CHECK(says([] { cli::require_two_devices_for_tp(1); }, "--parallel tp needs two GPUs and Level Zero shows 1"));
  cli::require_two_devices_for_tp(2);
  cli::require_not_four_for_tp(2);
  cli::require_not_four_for_tp(3);
  CHECK(says([] { cli::require_not_four_for_tp(4); }, "tp across four cards"));
  cli::PipelineArgs not_tp;
  cli::check_tp(not_tp, {true, true});   // not tp: nothing to refuse here
  for (const char* bad : {"0", "2", "3", "", "two", "PP", "TP", "4096"})
    CHECK(says([&] { cli::parse_parallel(bad, p); }, "--parallel expects auto, 1, tp, replica or replica-tp"));
  // replica - one engine per card
  cli::parse_parallel("replica", p);
  CHECK(p.mode == cli::Parallel::Replica && p.replica() && p.given());
  CHECK(says([&] { cli::refuse_replica_in_decode(p); }, "--parallel replica is b70-serve's"));
  CHECK(says([] { cli::check_replica_model("LlamaForCausalLM", "llama"); },
             "--parallel replica does not run this model"));
  CHECK(says([] { cli::check_replica_model("", ""); }, "no readable config.json"));
  cli::check_replica_model("Qwen3_5ForConditionalGeneration", "Qwen3.8");     // no throw
  CHECK(says([] { cli::require_two_devices_for_replica(1); }, "--parallel replica needs two GPUs"));
  cli::require_two_devices_for_replica(2);
  cli::PipelineArgs none;
  cli::refuse_replica_in_decode(none);
}
// The served name (cli/served_name.h) and the --spec rule (cli/spec_args.h).
void check_names_and_spec() {
  CHECK(cli::served_name("urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ") == "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ");
  CHECK(cli::served_name("/home/u/.cache/huggingface/hub/models--urakozz--Kolibri-1/snapshots/abc/") ==
        "urakozz/Kolibri-1");
  CHECK(cli::served_name("/data/checkpoints/my-model/") == "my-model");
  CHECK(cli::served_name("./tests/model/kolibri1") == "kolibri1");

  using cli::SpecKind;
  const cli::Spec q = cli::resolve_spec("auto", false, 0, false);
  CHECK(q.kind == SpecKind::Mtp && q.adaptive && q.max_k == 3u);
  const cli::Spec f = cli::resolve_spec("mtp", true, 2, false);
  CHECK(f.kind == SpecKind::Mtp && f.adaptive && f.max_k == 2u);
  const cli::Spec d = cli::resolve_spec("dflash", false, 0, true);
  CHECK(d.kind == SpecKind::DFlash && d.adaptive && d.max_k == 7u);   // the 4-row and 8-row verify lists
  CHECK(cli::resolve_spec("off", false, 0, false).kind == SpecKind::Off);
  CHECK(says([] { cli::resolve_spec("mtp", true, 4, false); }, "expects 1..3"));
  CHECK(says([] { cli::resolve_spec("dflash", true, 16, false); }, "expects 1..15"));
  CHECK(says([] { cli::resolve_spec("off", true, 2, false); }, "--spec off has none"));
  CHECK(says([] { cli::resolve_spec("mtp", false, 0, true); }, "--draft-model needs --spec dflash"));
  CHECK(says([] { cli::parse_spec("eagle"); }, "--spec expects auto, off, mtp or dflash"));
  CHECK(says([] { cli::parse_spec("lookup"); }, "got 'lookup'"));
  // b70-serve's --spec auto on Qwen3.8: the drafter when it is in the HF cache and a card's requests fit its slots.
  CHECK(cli::auto_keeps_mtp("urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound", 1, 4).empty());
  CHECK(cli::auto_keeps_mtp("z-lab/Qwen3.8-27B-DFlash2", 4, 4).empty());
  CHECK(cli::auto_keeps_mtp("", 1, 4).find("no DFlash 2 drafter in the HF cache") == 0);
  CHECK(cli::auto_keeps_mtp("z-lab/Qwen3.8-27B-DFlash2", 5, 4).find("gives a card 5 requests") != std::string::npos);
  // the same limit on Qwen3.8-Flash-Next / Qwen4-35B-A3B (cli::qwen4exp::auto_keeps_head): tp at 8 requests (4 a card,
  // the two groups of drafter sessions) takes the drafter, at 16 (8 a card) keeps MTP
  CHECK(cli::dflash_slots_exceeded(4, 4).empty());
  CHECK(cli::dflash_slots_exceeded(8, 4) ==
        "--max-num-seqs gives a card 8 requests at once; the DFlash 2 drafter serves up to 4");

}

// The hardware gate's rule on made-up driver reports: one or two B70s pass, with the smaller card's memory;
// everything else is refused by name.
void check_hardware_rule() {
  const auto b70 = [](size_t bytes = 32530000000ull) {
    l0::GpuInfo g;
    g.vendor_id = 0x8086;
    g.device_id = 0xE223;
    g.name = "Intel(R) Graphics [0xe223]";
    g.xe_cores = 32;
    g.eus = 256;
    g.max_clock_mhz = 2800;
    g.memory_bytes = bytes;
    return g;
  };
  l0::GpuInfo b65 = b70(32000000000ull);
  b65.device_id = 0xE222;
  b65.name = "Intel(R) Graphics [0xe222]";
  b65.xe_cores = 20;
  b65.eus = 160;
  b65.max_clock_mhz = 2400;
  cli::Hardware hw = cli::check_hardware({b70()}, false);
  CHECK(hw.cards == 1 && hw.card_bytes == 32530000000ull && !hw.experimental);
  hw = cli::check_hardware({b70(32530000000ull), b70(32000000000ull)}, true);
  CHECK(hw.cards == 2 && hw.card_bytes == 32000000000ull && !hw.experimental);
  hw = cli::check_hardware({b65}, false);
  CHECK(hw.cards == 1 && hw.card_bytes == 32000000000ull && !hw.experimental);
  auto smaller_b65 = b65;
  smaller_b65.memory_bytes = 31900000000ull;
  hw = cli::check_hardware({b65, smaller_b65}, true);
  CHECK(hw.cards == 2 && hw.card_bytes == 31900000000ull && !hw.experimental);
  hw = cli::check_hardware({b65, b65}, false);   // no peer access: one card, with the reason
  CHECK(hw.cards == 1 && hw.visible == 2 && hw.pairs.empty() && hw.card_bytes == 32000000000ull);
  CHECK(hw.no_peer.find("the two visible cards cannot access each other's memory") == 0);
  CHECK(cli::check_hardware({b65, b65}, true).no_peer.empty() && cli::check_hardware({b65}, false).no_peer.empty());
  CHECK(says([&] { cli::check_hardware({b70(), b65}, false); },
             "Intel Arc Pro B70 with an Intel Arc Pro B65: use one visible card"));
  CHECK(says([&] { cli::check_hardware({b65, b70()}, true); },
             "Intel Arc Pro B65 with an Intel Arc Pro B70: use one visible card"));
  CHECK_EQ(cli::card_line(b65, 0), "card 0: Intel Arc Pro B65 (0xE222), 20 Xe-cores, 160 EUs, 2400 MHz, 32.0 GB");
  CHECK_EQ(cli::card_line(b70(), 1), "card 1: Intel Arc Pro B70 (0xE223), 32 Xe-cores, 256 EUs, 2800 MHz, 32.5 GB");
  l0::GpuInfo b580 = b65;
  b580.device_id = 0xE20B;
  b580.name = "Intel(R) Graphics [0xe20b]";
  b580.max_clock_mhz = 2850;
  b580.memory_bytes = 12884901888ull;
  hw = cli::check_hardware({b580}, false);
  CHECK(hw.cards == 1 && hw.card_bytes == 12884901888ull && hw.experimental);
  CHECK(says([&] { cli::check_hardware({b70(), b580}, false); },
             "Intel Arc Pro B70 with an Intel Arc B580: use one visible card"));
  CHECK(says([&] { cli::check_hardware({b580, b70()}, true); },
             "Intel Arc B580 with an Intel Arc Pro B70: use one visible card"));
  CHECK_EQ(cli::card_line(b580, 0), "card 0: Intel Arc B580 (0xE20B), 20 Xe-cores, 160 EUs, 2850 MHz, 12.9 GB");
  CHECK(says([] { cli::check_hardware({}, false); }, "no GPU"));
  hw = cli::check_hardware({b70(), b70(), b70()}, true);
  CHECK(hw.cards == 2u && hw.visible == 3u && hw.pairs.size() == 1);
  hw = cli::check_hardware({b70(), b70(), b70(), b70()}, true);
  CHECK(hw.cards == 4u && hw.visible == 4u && hw.pairs.size() == 2);
  CHECK(says([&] { cli::check_hardware({b70(), b70(), b70(), b70(), b70()}, true); }, "5 GPUs visible"));
  l0::GpuInfo g = b70();
  g.vendor_id = 0x10DE;
  CHECK(says([&] { cli::check_hardware({g}, false); }, "is not an Intel GPU (vendor 0x10DE)"));
  g = b70();
  g.device_id = 0xE211;
  g.name = "Intel(R) Graphics [0xe211]";
  g.memory_bytes = 25200000000ull;
  hw = cli::check_hardware({g}, false);
  CHECK(hw.cards == 1 && hw.card_bytes == 25200000000ull && !hw.experimental);
  CHECK_EQ(cli::check_hardware({g, g}, true).cards, 2u);
  CHECK(says([&] { cli::check_hardware({b70(), g}, true); },
             "Intel Arc Pro B70 with an Intel Arc Pro B60: use one visible card"));
  g.device_id = 0x56A0;
  CHECK(says([&] { cli::check_hardware({g}, false); },
             "device id 0x56A0) is not a supported card: b70 supports the Intel Arc Pro B70, B65, B60, B580 and the D270"));
  for (const uint32_t id : {0x674Cu, 0x6751u, 0x6756u}) {
    g.device_id = id;
    CHECK(cli::check_hardware({g}, false).experimental);
  }
  CHECK(says([&] { cli::check_hardware({b70(), g}, true); }, "Intel Arc Pro B70 with an Intel D270: use one visible card"));
  g = b70();
  g.xe_cores = 20;
  CHECK_EQ(cli::check_hardware({g}, false).cards, 1u);
  CHECK_EQ(cli::check_hardware({b70(), g}, true).cards, 2u);
  std::printf("hardware gate: B70, B65 and B60 pass with matching cards, mixed pairs are refused, the D270 is experimental\n");
}
}  // namespace

// --max-num-seqs: tp 1..16 (one pool over both cards), replica 2..16 (2 unasked).
void check_max_num_seqs() {
  cli::PipelineArgs a;
  CHECK_EQ(cli::check_max_num_seqs(a, 1, false), 1u);
  CHECK_EQ(cli::check_max_num_seqs(a, 4, true), 4u);
  cli::PipelineArgs tp;
  cli::parse_parallel("tp", tp);
  CHECK_EQ(cli::check_max_num_seqs(tp, 1, true), 1u);
  for (uint32_t n = 2; n <= 16; ++n) CHECK_EQ(cli::check_max_num_seqs(tp, n, true), n);
  CHECK(says([&] { cli::check_max_num_seqs(tp, 17, true); }, "--parallel tp runs at most 16 requests at once"));
  cli::PipelineArgs rep;
  cli::parse_parallel("replica", rep);
  CHECK_EQ(cli::check_max_num_seqs(rep, 1, false), 2u);
  CHECK_EQ(cli::check_max_num_seqs(rep, 16, true), 16u);
  CHECK(says([&] { cli::check_max_num_seqs(rep, 17, true); }, "two cards run at most 16 requests"));
  CHECK(says([&] { cli::check_max_num_seqs(rep, 1, true); }, "--parallel replica runs a request on each card"));
  // After the hardware gate, the mode settled.
  const auto limit = [](cli::Parallel mode, uint32_t n, uint32_t cards) {
    return [=] {
      cli::PipelineArgs x;
      x.mode = mode;
      cli::check_slot_limit(x, n, cards);
    };
  };
  limit(cli::Parallel::Tp, 16, 2)();
  limit(cli::Parallel::One, 8, 1)();
  CHECK(says(limit(cli::Parallel::One, 9, 1), "one card runs at most 8 requests"));
  CHECK(says(limit(cli::Parallel::Tp, 17, 2), "--parallel tp runs at most 16 requests at once"));
  CHECK(says(limit(cli::Parallel::One, 9, 2), "--parallel tp runs up to 16 on two, replica 16"));
  // Four cards: two pairs; replica-tp takes 1 to 32 and needs four cards.
  CHECK_EQ(cli::pair_count(4), 2u);
  CHECK_EQ(cli::pair_count(2), 1u);
  CHECK_EQ(cli::per_pair_requests(7, 2), 4u);
  CHECK(says(limit(cli::Parallel::ReplicaTp, 33, 4), "replica-tp runs at most 32"));
  cli::PipelineArgs rtp;
  cli::parse_parallel("replica-tp", rtp);
  CHECK(rtp.mode == cli::Parallel::ReplicaTp && rtp.pairs() && rtp.given() && !rtp.replica());
  CHECK_EQ(cli::check_max_num_seqs(rtp, 1, true), 1u);
  CHECK_EQ(cli::check_max_num_seqs(rtp, 32, true), 32u);
  CHECK(says([&] { cli::check_max_num_seqs(rtp, 33, true); }, "replica-tp runs at most 32 requests"));
  CHECK(says([] { cli::require_four_devices_for_pairs(2); }, "needs four GPUs; 2 usable"));
  cli::require_four_devices_for_pairs(4);
  CHECK(says([&] { cli::PipelineArgs x; cli::parse_parallel("replica-x", x); }, "auto, 1, tp, replica or replica-tp"));
  // No N up to 16 is refused on four cards, and a pair never gets more than kTpSlots requests.
  for (uint32_t n = 1; n <= 2 * cli::kTpSlots; ++n) {
    CHECK(cli::per_pair_requests(n, cli::pair_count(4)) <= cli::kTpSlots);
    limit(cli::Parallel::ReplicaTp, n, 4)();
    CHECK_EQ(cli::check_max_num_seqs(rtp, n, true), n);
  }
  // Qwen3.8 has sequence slots - several requests a card.
  CHECK(cli::slots_architecture("Qwen3_5ForConditionalGeneration"));
  CHECK(!cli::slots_architecture("LlamaForCausalLM"));
}

// --parallel auto over every model, card count and number of requests. The prompt pass and the asked context are no inputs:
// the mode is the same with l0 and l0-int8, at --max-len auto and any length.
void check_auto() {
  using cli::Parallel;
  struct Want {
    const cli::ParallelModel& model;
    Parallel two, four_one, four_two, four_many;   // two cards with any requests; four with 1, 2 and 8 or 16
  };
  constexpr Parallel One = Parallel::One, Tp = Parallel::Tp, Pairs = Parallel::ReplicaTp;
  const Want wants[] = {{cli::kParallelQwen38, Tp, Tp, Pairs, Pairs},     {cli::kParallelQwen4, Tp, Tp, Pairs, Pairs},
                        {cli::kParallelFlashNext, Tp, Tp, Pairs, Pairs}, {cli::kParallelInkling, Tp, Tp, Tp, Pairs},
                        {cli::kParallelMuse, Tp, Tp, Tp, Tp},            {cli::kParallelD1, One, One, One, One}};
  CHECK_EQ(std::size(wants), cli::kParallelModels.size());
  for (const Want& w : wants) {
    for (const uint32_t n : {1u, 2u, 8u, 16u}) {
      CHECK(cli::choose_parallel(w.model, 1, n).mode == One);
      CHECK(cli::choose_parallel(w.model, 2, n).mode == w.two);
      CHECK(cli::choose_parallel(w.model, 4, n).mode == (n == 1 ? w.four_one : n == 2 ? w.four_two : w.four_many));
      // two cards that cannot reach each other's memory: one, and why
      const cli::ParallelChoice apart = cli::choose_parallel(w.model, 1, n, "no peer access");
      CHECK(apart.mode == One && (!w.model.tp || apart.why == "no peer access"));
      // an option of one card alone; the model that does not fit one keeps two
      const cli::ParallelChoice held = cli::choose_parallel(w.model, 2, n, "", "an option");
      CHECK(held.mode == (w.model.one_card ? One : Tp) && (held.why == "an option") == w.model.one_card);
    }
    for (const uint32_t cards : {1u, 2u, 4u}) CHECK(!cli::choose_parallel(w.model, cards, 1).why.empty());
    for (const Parallel asked : {One, Tp, Parallel::Replica, Pairs})   // an asked mode stays
      CHECK(cli::resolve_parallel(asked, w.model, 2, 1) == asked);
  }
}

int main() {
  check_parse();
  check_names_and_spec();
  check_hardware_rule();
  check_max_num_seqs();
  check_auto();
  std::printf("pipeline_args_test: OK\n");
  return 0;
}
