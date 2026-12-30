#pragma once
// b70-decode for a model of the registry: greedy ids of one request behind the prompt pass, the bench's rows,
// and a profile: each kernel's time on the card, of a prompt and of the rounds of one request or several. The copy, its
// drafter and its rounds are those b70-serve runs (mqb/serve/mqb_served.h).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli/family_taps.h"
#include "common/chrome_trace.h"
#include "l0/error.h"
#include "model/model_family.h"
#include "mqb/engine/launch_times.h"
#include "mqb/serve/family_copy.h"
#include "mqb/serve/family_drafter.h"
#include "mqb/serve/host_table.h"
#include "mqb/serve/mqb_served.h"

namespace cli {

struct FamilyDecodeArgs {
  uint32_t cards = 1;
  MaxLenArg max_len;
  size_t reserve = 0;
  model::CopyAsk ask;                 // the K/V form, the pass and its chunk, the options
  mqb::serve::FamilyDrafter drafter;              // none: a round is a step of one row
  std::vector<uint32_t> ids;          // --ids: the prompt, then `n` greedy ids behind it
  uint32_t n = 0;
  std::vector<uint32_t> bench_ids;    // --bench: the longest of `lengths`, each read and `tg` ids timed behind it
  std::vector<uint32_t> lengths;
  uint32_t tg = 0;
  std::vector<std::vector<uint32_t>> taps_of;   // --dump-taps: the prompts, `n` greedy ids behind each, and
  std::vector<std::string> taps_to;             // the file of each
  uint32_t profile_steps = 0;         // --profile: bench_ids read, then so many rounds of `ask.requests` requests, with an event a launch
};

// One greedy text at a time on a place of the copy.
class Writer {
 public:
  explicit Writer(mqb::serve::MqbServed& served, uint32_t place = 0) : served_(served), place_(place) {}

  // Reads `prompt` and writes the first of the `n` ids behind it; `each` is given every one of them, `called` follows
  // every call of the prompt pass.
  void read(std::span<const uint32_t> prompt, uint32_t n, std::function<void(uint32_t)> each = {},
            const std::function<void()>& called = {}) {
    pages(prompt.size() + n + served_.step_rows());
    text_ = {};
    text_.left = n, text_.each = std::move(each);
    rounds_ = 0;
    served_.rounds().begin(place_, prompt);
    for (size_t at = 0; at < prompt.size();) {
      const mqb::berghain::Reading r{.request = place_, .ids = prompt.subspan(at), .text = &text_};
      const mqb::berghain::Round::Outcome& o = served_.rounds().step({}, {&r, 1})[0];
      if (o.lost) throw std::runtime_error(std::string(served_.rounds().failure()));
      const uint32_t rows = o.read;
      if (rows == 0) throw std::logic_error("a prompt call read no row");
      at += rows;
      if (called) called();
    }
  }
  // The place emptied and left behind `prompt`, which may be empty, with pages for `upto` positions; no text begins.
  void place(std::span<const uint32_t> prompt, size_t upto) {
    if (prompt.empty()) return pages(upto);
    read(prompt, uint32_t(upto - prompt.size()));
    end();
  }
  void round() {
    Writer* const own = this;
    together(served_, {&own, 1});
  }
  // One round of all of `writers`, each on a place of its own.
  static void together(mqb::serve::MqbServed& served, std::span<Writer* const> writers) {
    std::vector<mqb::berghain::Writing> all;
    for (Writer* const w : writers) all.push_back({.request = w->place_, .text = &w->text_}), ++w->rounds_;
    for (const mqb::berghain::Round::Outcome& o : served.rounds().step(all, {}))
      if (o.lost) throw std::runtime_error(std::string(served.rounds().failure()));
  }
  uint32_t left() const { return text_.left; }
  uint32_t wrote() const { return text_.wrote; }
  // Nothing of the text waits on the cards behind it.
  void end() { served_.rounds().step({}, {}); }
  std::string counts() const {   // of the text, for its line
    return std::format(", {:d} rounds, {:.2f} ids a round, {:d} of {:d} drafts kept", rounds_,
                       double(text_.wrote - 1) / std::max(1u, rounds_), text_.kept, text_.drafted);
  }

 private:
  struct Text final : mqb::berghain::Text {
    uint32_t left = 0, wrote = 0, drafted = 0, kept = 0;
    std::function<void(uint32_t)> each;
    uint32_t takes(std::span<const uint32_t> ids, uint32_t tried) override {
      const uint32_t n = std::min(uint32_t(ids.size()), left);
      if (each)
        for (const uint32_t id : ids.first(n)) each(id);
      left -= n, wrote += n;
      drafted += tried, kept += uint32_t(ids.size()) - 1;
      return std::max(1u, n);
    }
  };

  void pages(size_t positions) {
    served_.reset(place_);
    const uint32_t upto = uint32_t(std::min<size_t>(positions, served_.max_len()));
    if (!served_.take_pages(place_, upto)) throw std::runtime_error("no K/V pages for " + std::to_string(upto) + " positions");
  }

  mqb::serve::MqbServed& served_;
  const uint32_t place_;
  Text text_;
  uint32_t rounds_ = 0;
};

// The ids a request writes at most while it is profiled: its first, the rounds timed without events and with them, and the one
// that records the lists between them.
inline uint32_t profiled_ids(const FamilyDecodeArgs& a) {
  return 1 + (2 * a.profile_steps + 1) * (1 + (a.drafter.kind ? a.drafter.most : 0));
}

template <class Redirect>
int run_family_decode(const model::ModelFamily& family, const Checkpoint& checkpoint, const FamilyDecodeArgs& a) {
  using Clock = std::chrono::steady_clock;
  const auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
  const model::FamilyInfo& info = family.info();
  const std::vector<std::unique_ptr<l0::Context>> own = mqb::serve::open_cards(a.cards);
  std::vector<l0::Context*> ctx;
  std::vector<size_t> memory;
  for (const auto& c : own) ctx.push_back(c.get()), memory.push_back(c->memory_bytes());
  const auto beside = [&](const model::CopyAsk& x, uint32_t n) { return a.drafter.bytes(family, checkpoint.facts(), x, n); };
  std::vector<model::CopyAsk::Option> options(a.ask.options.begin(), a.ask.options.end());
  model::CopyAsk first = a.ask;
  first.options = options;
  const auto plan = [&] {
    const model::CopyAsk x = mqb::serve::fit(family, checkpoint.facts(), first, memory, a.reserve, a.max_len, beside);
    return std::vector<mqb::serve::CopyPlan>{{x, mqb::serve::spare(family, checkpoint.facts(), x, memory, a.reserve, beside)}};
  };
  std::vector<mqb::serve::CopyPlan> plans = plan();
  mqb::serve::settle_table(family, checkpoint.facts(), options, plans, {}, plan);
  const model::CopyAsk& ask = plans[0].ask;
  size_t tapped = 0;
  for (const auto& ids : a.taps_of) tapped = std::max(tapped, ids.size() + a.n);
  const size_t longest = std::max({tapped, a.ids.empty() ? 0 : a.ids.size() + a.n, a.lengths.empty() ? 0 : size_t(std::ranges::max(a.lengths)) + a.tg,
                                   a.profile_steps ? a.bench_ids.size() + profiled_ids(a) : 0});
  if (longest > ask.max_len)
    throw std::runtime_error("the prompt and the ids behind it are " + std::to_string(longest) + " positions, past the " +
                             std::to_string(ask.max_len) + " of --max-len");

  std::unique_ptr<mqb::serve::MqbServed> made;
  {
    Redirect redirect;
    made = std::make_unique<mqb::serve::MqbServed>(ctx, family, *info.settings, checkpoint.facts(), ask, plans[0].spare);
    const mqb::serve::MqbServed::Drafter d{.kind = a.drafter.kind, .path = a.drafter.path, .most = a.drafter.most};
    if (d.kind) made->draft_with({&d, 1}, /*copies=*/a.taps_to.empty());
  }
  mqb::serve::MqbServed& served = *made;
  mqb::engine::Copy& copy = served.copy();
  copy.conductor().borrows_itself();
  served.warm();
  for (uint32_t r = 0; r < a.cards; ++r) {
    const model::FamilyCard::Memory m = copy.share(r).memory();
    std::print(stderr, "{}, card {:d} of {:d}: weights {:.3f} GB, kv {:.3f} GB, state {:.3f} GB, scratch {:.3f} GB, "
               "max_len {:d}\n", info.name, r, a.cards, m.weights / 1e9, m.kv / 1e9, m.state / 1e9, m.scratch / 1e9,
               ask.max_len);
  }
  if (ask.pass == model::PromptPass::L0Int8) std::print(stderr, "{}\n", int8_prefill_text(*info.settings));
  if (a.drafter.kind)
    std::print(stderr, "drafts: {}, up to {:d} a round{}{}; copies of the text's own ids beside them\n", a.drafter.kind->name(),
               a.drafter.most, a.drafter.path.empty() ? "" : ", ", a.drafter.path);

  if (!a.taps_to.empty()) {
    TapReader taps(copy, ctx);
    for (size_t i = 0; i < a.taps_to.size(); ++i) {
      const auto t0 = Clock::now();
      Writer reader(served);
      TapDump dump = dump_taps(copy, taps, a.drafter.wants.layers, info.vocab_used, a.taps_of[i], a.n,
                               [&](std::span<const uint32_t> ids, size_t upto) { reader.place(ids, upto); });
      dump.snapshot = checkpoint.facts().dir;
      dump.kv = ask.kv == model::KvForm::Int8 ? "int8" : "bf16";
      dump.write(a.taps_to[i]);
      std::print(stderr, "{} tap dump {}: {:d} prompt ids (taps from {:d}), {:d} generated, {:.0f} s\n", info.name,
                 a.taps_to[i], dump.n_prompt, dump.tap_from, a.n, ms_since(t0) / 1000.0);
    }
    return 0;
  }

  Writer writer(served);
  if (!a.ids.empty()) {
    const auto t0 = Clock::now();
    writer.read(a.ids, a.n, [](uint32_t id) {
      std::print("{:d}\n", id);
      std::fflush(stdout);
    });
    const double read_ms = ms_since(t0);
    const auto t1 = Clock::now();
    while (writer.left()) writer.round();
    const double ms = ms_since(t1);
    std::print(stderr, "--ids: {:d} prompt ids in {:.1f} ms, {:d} ids behind the first, {:.2f} t/s{}\n", a.ids.size(), read_ms,
               a.n - 1, ms > 0.0 ? 1000.0 * (a.n - 1) / ms : 0.0, writer.counts());
    writer.end();
  }
  if (a.profile_steps) {
    using mqb::engine::LaunchTimes;
    namespace trace = common::chrome_trace;
    // Sample the card clock between two host readings. The events of this list precede that sample.
    const auto trace_list = [&](uint32_t r, const l0::Launches& list, std::string_view phase) {
      if (!trace::enabled() || !list.size()) return;
      const l0::TimerCalib timer = l0::TimerCalib::query(*ctx[r]);
      uint64_t host = 0, ticks = 0;
      const double before = trace::now_us();
      ZE_CHECK(zeDeviceGetGlobalTimestamps(ctx[r]->device(), &host, &ticks));
      const double now = (before + trace::now_us()) / 2;
      const double device = double(ticks & timer.mask()) / timer.cycles_per_us;
      for (size_t i = 0; i < list.size(); ++i) {
        const auto span = list.span(i);
        double age = device - span.start;
        if (age < 0) age += (double(timer.mask()) + 1) / timer.cycles_per_us;
        trace::complete(trace::kPidGpu, trace::gpu_compute_tid(r), phase, list.labels()[i], now - age, span.end - span.start);
      }
    };
    // `rows`: of the list whose launches are told apart; `wall`: us, 0: of several lists at once.
    const auto print = [&](const std::string& what, const std::vector<LaunchTimes>& times, uint32_t rows, double n, double wall) {
      for (uint32_t r = 0; r < a.cards; ++r) {
        const LaunchTimes& t = times[r];
        std::print("{}, {}, card {:d} of {:d}\n", info.name, what, r, a.cards);
        const auto table = [&](const char* of, std::vector<LaunchTimes::Row> all, bool by_time) {
          if (by_time) std::ranges::stable_sort(all, std::ranges::greater{}, &LaunchTimes::Row::us);
          std::print("\n{:>12} {:>10} {:>7}  {}\n", "us", "launches", "%", of);
          for (const auto& row : all)
            std::print("{:12.2f} {:10.1f} {:7.2f}  {}\n", row.us / n, row.launches / n, 100.0 * row.us / t.us, row.name);
        };
        table("kernel, binary", t.kernels, true);
        table("layer", t.layers, false);
        if (!t.stood.empty()) table("nothing ran ahead of: kernel, binary", t.stood, true);
        if (rows != 0) {
          std::print("\n");
          for (const auto& row : t.each) std::print("launch {:d}-row {:.2f} us d{:d} {}\n", rows, row.us / row.launches, r, row.name);
        }
        std::print("\nkernels {:.2f} us in {:.1f} launches", t.us / n, t.launches / n);
        // the wall holds a flush to host memory a launch, which a list without events does not have
        if (wall > 0.0) std::print("; the call {:.2f} us, with an event a launch", wall / n);
        std::print("\n\n");
      }
    };
    const uint32_t requests = ask.requests, most = profiled_ids(a);
    std::vector<std::unique_ptr<Writer>> places;
    std::vector<Writer*> writers;
    for (uint32_t q = 0; q < requests; ++q) writers.push_back(places.emplace_back(std::make_unique<Writer>(served, q)).get());
    std::vector<LaunchTimes> prompt(a.cards);
    writers[0]->read(a.bench_ids, 1);   // a fresh process's first pass is slower than every later one
    copy.prompt_copy().profile(true);
    const auto t0 = Clock::now();
    uint32_t chunk = 0;
    writers[0]->read(a.bench_ids, most, {}, [&] {
      for (uint32_t r = 0; r < a.cards; ++r) {
        const l0::Launches& ran = copy.prompt_copy().launches(r);
        trace_list(r, ran, "prefill");
        prompt[r].add(ran);
        std::vector<l0::Event::Span> spans;
        for (size_t i = 0; i < ran.size(); ++i) spans.push_back(ran.span(i));
        prompt[r].add_stood(ran.labels(), spans);
        for (size_t i = 0; i < ran.size(); ++i)   // its start behind the call's first launch, its time
          std::print("prompt launch {:.2f} {:.2f} us d{:d} {}\n", spans[i].start - spans[0].start, ran.us(i), r, ran.labels()[i]);
      }
      for (const auto& c : copy.prompt().last_plan().chunks) chunk = std::max(chunk, uint32_t(c.rows));
    });
    const double read_us = 1000.0 * ms_since(t0);
    copy.prompt_copy().profile(false);
    print(std::format("a prompt of {:d} ids in chunks of {:d}", a.bench_ids.size(), chunk), prompt, 0, 1.0, read_us);
    for (uint32_t q = 1; q < requests; ++q) {   // each a text of its own: the prompt from another id on
      std::vector<uint32_t> ids(a.bench_ids);
      std::ranges::rotate(ids, ids.begin() + std::ptrdiff_t(size_t(q) * ids.size() / requests));
      writers[q]->read(ids, most);
    }

    const auto wrote = [&] {
      uint32_t n = 0;
      for (const Writer* w : writers) n += w->wrote();
      return n;
    };
    const uint32_t before = wrote();
    std::vector<double> plain;   // ms: their median, as a round that takes a list for the first time records it
    for (uint32_t s = 0; s < a.profile_steps; ++s) {
      const auto t1 = Clock::now();
      Writer::together(served, writers);
      plain.push_back(ms_since(t1));
    }
    std::ranges::nth_element(plain, plain.begin() + std::ptrdiff_t(plain.size() / 2));
    const double plain_ms = plain[plain.size() / 2];
    const uint32_t ids = wrote() - before;
    writers[0]->end();   // no draft waits on the lists recorded again
    copy.conductor().profile(true);
    Writer::together(served, writers);   // records the lists
    for (uint32_t r = 0; r < a.cards; ++r) copy.conductor().card(r).ran();
    struct Sums {
      std::vector<LaunchTimes> cards;
      uint32_t runs = 0;
    };
    std::map<uint32_t, Sums> lists;   // by the table's row
    double wall = 0.0;
    for (uint32_t s = 0; s < a.profile_steps; ++s) {
      const auto t2 = Clock::now();
      Writer::together(served, writers);
      wall += 1000.0 * ms_since(t2);
      for (uint32_t r = 0; r < a.cards; ++r)
        for (const auto& ran : copy.conductor().card(r).ran()) {
          Sums& of = lists[ran.key.list];
          of.cards.resize(a.cards);
          trace_list(r, *ran.launches, "decode");
          of.cards[r].add({&ran, 1});
          if (r == 0) ++of.runs;
        }
    }
    writers[0]->end();
    copy.conductor().profile(false);
    std::print("{}, a round of {:d} request{} behind {:d} ids each, of {:d}: {:.3f} ms the median, {:.2f} ids; with an event a launch {:.3f} ms the mean\n",
               info.name, requests, requests == 1 ? "" : "s", a.bench_ids.size(), a.profile_steps, plain_ms, double(ids) / a.profile_steps,
               wall / a.profile_steps / 1000.0);
    if (a.drafter.kind) std::print("the first of them{}\n", writers[0]->counts());
    std::print("\n");
    for (const auto& [list, of] : lists) {   // the drafter's own lists are not among them
      const model::ListRow& row = copy.share(0).lists()[list];
      print(std::format("a {} of {:d} row{}, the mean of {:d} in {:d} rounds of {:d} request{}", common::enum_name(row.role), row.rows,
                        row.rows == 1 ? "" : "s", of.runs, a.profile_steps, requests, requests == 1 ? "" : "s"),
            of.cards, row.role == model::ListRole::Step || row.role == model::ListRole::Tree ? row.rows : 0, of.runs,
            lists.size() == 1 && !a.drafter.kind ? wall : 0.0);
    }
  }
  if (a.lengths.empty()) return 0;

  const char* sha = std::getenv("B70_GIT_SHA");   // a tree copied without .git cannot know its commit
  const std::string tags = std::string(sha && *sha ? sha : "unknown") +
                           (ask.kv == model::KvForm::Int8 ? " int8-kv" : "") +
                           (a.cards > 1 ? " tp" + std::to_string(a.cards) : "") +
                           (a.drafter.kind ? " " + std::string(a.drafter.kind->name()) : "");
  const char* const pass = ask.pass == model::PromptPass::L0Int8 ? "l0-int8" : "l0";
  const auto timed = [&](uint32_t length, bool print) {
    const auto t0 = Clock::now();
    writer.read(std::span(a.bench_ids).first(length), a.tg + 1);
    const double read_ms = ms_since(t0);
    const auto t1 = Clock::now();
    while (writer.left()) writer.round();
    const double ms = ms_since(t1);
    writer.end();
    if (!print) return;
    if (a.drafter.kind) std::print(stderr, "{:d} ids of context{}\n", length, writer.counts());
    std::print("| b70-decode {} | {:d} | {:d} | {:.2f} | {:.2f} |\n", tags, length, a.tg, 1000.0 * a.tg / ms, ms / a.tg);
    std::print("| b70-decode {} {} pp | {:d} | {:d} | {:.1f} | {:.2f} |\n", tags, pass, length,
               copy.prompt().last_plan().chunks.at(0).rows, read_ms, 1000.0 * length / read_ms);
  };
  timed(a.lengths[0], false);   // a fresh process's first pass is slower than every later one
  for (const uint32_t length : a.lengths) timed(length, true);
  return 0;
}

}  // namespace cli
