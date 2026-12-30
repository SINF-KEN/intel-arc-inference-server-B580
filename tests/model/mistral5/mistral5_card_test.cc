// Mistral 5's plug-in under the components that drive it, on one or two cards that are not there (l0/ze_null.h): the card engine
// and its conductor run its lists, XMXCaesar its prompt units and SpeculationEngine its drafting layer, over the model's
// real widths and no weights. Held here:
//   1. a share's memory is what the plan names before anything is loaded, and fits what the start gives it;
//   2. every list of the table runs, the cards with the launches their parts of the model ask for: chains, draft trees,
//      several requests in one step, their keeps, and a chat saved and restored;
//   3. a prompt runs every unit of every chunk: one chunk and several, one request and several side by side, snapshot
//      points, and each request's head;
//   4. rounds with the drafting layer;
//   5. the K/V pool grows into the experts' memory and gives it back.
//   mistral5_card_test [folder]: what the cards were asked is left there, a file a step and card.
// Skips (77) where the build holds none of the model's kernels.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "l0/ze_null.h"
#include "model/mistral5/card.h"
#include "model/mistral5/family.h"
#include "model/settings.h"
#include "mqb/engine/copy.h"
#include "mqb/prefill/xmx_caesar.h"

namespace {
using namespace model;
constexpr uint32_t kLen = 16384;
constexpr uint32_t kBlocks = 40, kFeeds = 32, kDelta = 32, kSparse = 4, kExperts = 28;   // of a card: its half of the sparse ones
std::string out_dir;

std::vector<std::string> launches(uint32_t card) {
  std::vector<std::string> out;
  std::istringstream in(ze_null::stream(card));
  for (std::string line; std::getline(in, line);) {
    const size_t at = line.find("launch ");
    if (at == std::string::npos) continue;
    const size_t from = line.find(':', at) + 1;
    out.push_back(line.substr(from, line.find(' ', from) - from));
  }
  return out;
}
size_t count(const std::vector<std::string>& of, const std::string& entry) { return size_t(std::ranges::count(of, entry)); }

// The model's plug-in with no checkpoint: its weights are never filled.
class Unloaded final : public ModelFamily {
 public:
  const FamilyInfo& info() const override { return mistral5::family().info(); }
  bool takes(const CheckpointFacts& c) const override { return mistral5::family().takes(c); }
  CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const override { return mistral5::family().crossings(ask, cards); }
  PoolGrowth pool_growth(const CopyAsk& ask, uint32_t cards) const override { return mistral5::family().pool_growth(ask, cards); }
  FamilyCard::Memory plan(const CheckpointFacts&, const CopyAsk& ask, uint32_t rank, uint32_t cards) const override {
    return mistral5::least(mistral5::model_of(nullptr, mistral5::nano(), ask, cards), rank);
  }
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts&, const CopyAsk& ask,
                                                 std::span<const CardSeat> seats) const override {
    std::vector<std::unique_ptr<FamilyCard>> out;
    for (auto& c : mistral5::shares(ctx, mistral5::model_of(nullptr, mistral5::nano(), ask, uint32_t(ctx.size())), seats, false))
      out.push_back(std::move(c));
    return out;
  }
};

size_t total(const FamilyCard::Memory& m) { return m.weights + m.kv + m.state + m.scratch; }

struct Copy {
  // `room`: a card's memory for its share.
  Copy(const CopyAsk& a, size_t room, uint32_t cards) : cards(cards), ask(settled(mistral5::family().info(), a, cards)) {
    ctx.push_back(std::make_unique<l0::Context>(0u));
    std::vector<l0::Context*> at{ctx[0].get()};
    if (cards == 2) {
      ctx.push_back(std::make_unique<l0::Context>(*ctx[0], 1u));
      at.push_back(ctx[1].get());
    }
    std::vector<size_t> spare;
    for (uint32_t r = 0; r < cards; ++r) {
      const size_t planned = total(family.plan({}, ask, r, cards));
      CHECK(planned <= room);
      spare.push_back(room - planned);
    }
    copy = std::make_unique<mqb::engine::Copy>(at, family, CheckpointFacts{}, ask, mqb::engine::Copy::prompt_of(kMistral5, cards, ask),
                                               mqb::engine::BatchCards::Prices{}, spare);
    const mistral5::Model m = mistral5::model_of(nullptr, mistral5::nano(), ask, cards);
    for (uint32_t r = 0; r < cards; ++r) {
      const FamilyCard::Memory held = copy->share(r).memory(), plan = family.plan({}, ask, r, cards);
      CHECK_EQ(held.kv, plan.kv);
      CHECK_EQ(held.state + mistral5::landing_bytes(m), plan.state);
      CHECK_EQ(held.scratch, plan.scratch);
      CHECK(held.weights >= plan.weights && total(held) <= room);
      CHECK_EQ(copy->share(r).state_bytes(), copy->share(0).state_bytes());
      CHECK_EQ(copy->share(r).kv_row_bytes(), copy->share(0).kv_row_bytes());
      std::printf("card %u: weights %.2f GB, kv %.2f, state %.2f, scratch %.2f; in host memory %.2f\n", r, held.weights / 1e9, held.kv / 1e9,
                  held.state / 1e9, held.scratch / 1e9, held.host / 1e9);
    }
  }
  mqb::engine::Conductor& conductor() { return copy->conductor(); }
  std::vector<std::vector<std::string>> asked(const std::string& step) {
    std::vector<std::vector<std::string>> by_card;
    for (uint32_t r = 0; r < cards; ++r) {
      by_card.push_back(launches(r));
      if (!out_dir.empty())
        std::ofstream(out_dir + "/c" + std::to_string(cards) + ".r" + std::to_string(ask.requests) + "." + step + ".c" + std::to_string(r)) << ze_null::stream(r);
    }
    ze_null::clear();
    return by_card;
  }
  uint32_t list(ListRole role, uint32_t rows) {
    const auto t = copy->share(0).lists();
    for (uint32_t i = 0; i < t.size(); ++i)
      if (t[i].role == role && t[i].rows == rows) return i;
    return UINT32_MAX;
  }

  uint32_t cards;
  CopyAsk ask;
  Unloaded family;
  std::vector<std::unique_ptr<l0::Context>> ctx;
  std::unique_ptr<mqb::engine::Copy> copy;
};

void steps(Copy& c) {
  mqb::engine::Conductor& m = c.conductor();
  const std::vector<uint32_t> ids(16, 7);
  const std::vector<std::vector<std::string>> start = c.asked("start");
  for (const ListRow& l : c.copy->share(0).lists()) {
    if (l.role != ListRole::Step && l.role != ListRole::Tree) continue;
    const bool tree = l.role == ListRole::Tree;
    const uint32_t n = std::max((l.rows + 15) / 16, std::min({c.ask.requests, l.most, l.rows / (tree ? 4 : 1), 4u}));
    std::vector<std::vector<uint8_t>> parents(n), paths(n);
    std::vector<mqb::engine::Run> runs;
    std::vector<mqb::engine::Keep> keeps;
    uint32_t left = l.rows;
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t rows = std::min(16u, (left + n - i - 1) / (n - i));
      left -= rows;
      runs.push_back({.request = i, .ids = std::span(ids).first(rows)});
      if (tree) {   // a chain with a second child of the pending id as its last row, which is kept
        for (uint32_t k = 0; k < rows; ++k) parents[i].push_back(uint8_t(k == 0 || k + 1 == rows ? 0 : k - 1));
        paths[i] = {0, uint8_t(rows - 1)};
        runs.back().parent = parents[i];
      }
      keeps.push_back({.request = i, .rows = tree ? 2u : 1u, .next = 9, .path = paths[i]});
    }
    CHECK_EQ(left, 0u);
    const uint32_t before = m.pos(0);
    CHECK_EQ(m.step(c.list(l.role, l.rows), runs, true).size(), size_t(l.rows));
    m.keep(keeps);
    CHECK_EQ(m.pos(0), before + (tree ? 2u : 1u));
    auto step = c.asked((tree ? "tree" : "step") + std::to_string(l.rows));
    for (uint32_t r = 0; r < c.cards; ++r) {
      CHECK_EQ(count(step[r], "drafter_candidate_values"), size_t(tree ? 0 : 1));   // a tree's list is behind the one of as many rows
      if (l.at_start) step[r].insert(step[r].begin(), start[r].begin(), start[r].end());
      CHECK_EQ(count(step[r], "residual_streams_step"), size_t(kBlocks + kFeeds + 1));
      CHECK_EQ(count(step[r], "experts_latent_plan"), size_t(kExperts));
      CHECK_EQ(count(step[r], "head_rows_best_rows"), size_t(1));
    }
    m.settle(0);   // what a run of several rows keeps is brought into its state in front of the next submission
    const bool kept = std::ranges::any_of(runs, [](const mqb::engine::Run& r) { return r.ids.size() > 1; });
    for (uint32_t r = 0; r < c.cards; ++r) CHECK_EQ(ze_null::stream(r).contains("submit "), kept);
    c.asked((tree ? "tree" : "step") + std::to_string(l.rows) + "-keep");
    std::vector<float> logits(mistral5::nano().vocab);
    m.read_rows(0, 1, logits.data(), logits.size());
    ze_null::clear();
  }
}

void chat(Copy& c) {
  mqb::engine::Conductor& m = c.conductor();
  const uint32_t pos = m.pos(0);
  std::vector<uint8_t> state(m.state_bytes()), kv(m.kv_bytes(pos));
  m.save_state(0, state.data());
  m.save_kv(0, 0, pos, kv.data());
  m.copier().save_wait();
  m.reset(0);
  CHECK(m.take_pages(0, pos));
  m.load_state(0, state.data(), pos);
  m.load_kv(0, 0, pos, kv.data());
  CHECK_EQ(m.pos(0), pos);
  m.idle();
  c.asked("chat");
}

void prompts(Copy& c) {
  mqb::engine::Conductor& m = c.conductor();
  const std::vector<uint32_t> ids(12000, 5);
  const auto read = [&](const std::string& name, std::vector<uint32_t> rows, std::vector<uint32_t> snaps) {
    for (uint32_t q = 0; q < rows.size(); ++q) m.reset(q);
    ze_null::clear();
    std::vector<mqb::prefill::Run> runs;
    for (uint32_t q = 0; q < rows.size(); ++q)
      runs.push_back({.request = q, .ids = std::span(ids).first(rows[q]), .last = true,
                      .snaps = q == 0 ? std::span<const uint32_t>(snaps) : std::span<const uint32_t>{}});
    std::vector<uint32_t> stored;
    std::vector<uint8_t> image(m.state_bytes());
    const mqb::prefill::Read r = c.copy->read({.runs = runs, .stored = [&](uint32_t request, uint32_t at) {
      stored.push_back(at);
      m.save_snapshot(request, at, image.data());
      m.copier().save_wait();
    }});
    CHECK(!r.lost && r.rows == rows);
    CHECK(stored == snaps);
    const size_t chunks = c.copy->prompt().last_plan().chunks.size();
    const auto pass = c.asked(name);
    for (uint32_t card = 0; card < c.cards; ++card) {
      CHECK_EQ(count(pass[card], "residual_streams_step"), (kBlocks + kFeeds + 1) * chunks);
      CHECK_EQ(count(pass[card], "experts_latent_prompt_norm"), kExperts * chunks);
    }
    std::printf("%s: %zu chunks, %zu launches a card\n", name.c_str(), chunks, pass[0].size());
    for (uint32_t q = 0; q < rows.size(); ++q) {
      m.set_pending(q, c.copy->prompt().head(q));
      CHECK_EQ(c.asked(name + ".head" + std::to_string(q))[0].size(), size_t(3));
      CHECK_EQ(m.pos(q), rows[q]);
    }
  };
  read("prompt60", {60}, {});
  read("prompt2040", {2040}, {});
  read("prompt12000", {12000}, {});
  read("prompt12000-points", {12000}, {4096, 11968});
  if (c.ask.requests > 1) read("prompts", {600, 1500, 90}, {});
}

void rounds(Copy& c) {
  using namespace mqb::speculation;
  mqb::engine::Conductor& m = c.conductor();
  SpeculationEngine& drafters = c.copy->drafters();
  ze_null::clear();
  const uint32_t source = drafters.load(*kind_of(kMtp), {});
  const auto lists = c.asked("draft-lists");   // every card ranks its part of the vocabulary, of the row the last one computes
  CHECK(count(lists.front(), "head_rows_best_rows") >= 3);
  if (c.cards == 2) {
    CHECK_EQ(count(lists[0], "head_rows_best_rows"), count(lists[1], "head_rows_best_rows"));
    CHECK_EQ(count(lists[0], "experts_latent_plan"), size_t(0));
  }
  CHECK_EQ(count(lists.back(), "experts_latent_plan"), count(lists.back(), "head_rows_best_rows"));
  CHECK_EQ(drafters.facts(source).most, 3u);
  const uint32_t n = std::min(c.ask.requests, 4u);
  const std::vector<uint32_t> ids(300, 5);
  for (uint32_t q = 0; q < n; ++q) {
    m.reset(q);
    const mqb::prefill::Run r{.request = q, .ids = std::span(ids).first(100 + q), .last = true};
    CHECK(!c.copy->read({.runs = {&r, 1}}).lost);
    m.set_pending(q, c.copy->prompt().head(q));
  }
  ze_null::clear();
  for (const uint32_t requests : {1u, n}) {
    std::vector<Ask> asks;
    for (uint32_t q = 0; q < requests; ++q) asks.push_back({.request = q, .pos = m.pos(q), .anchor = m.pending(q), .depth = 3});
    drafters.draft(source, asks);
    for (uint32_t r = 0; r < c.cards; ++r) {
      const std::string all = ze_null::stream(r);
      size_t n = 0;
      for (size_t at = 0; (at = all.find("submit ", at)) != std::string::npos; ++at) ++n;
      CHECK_EQ(n, size_t(3));   // a step a draft
    }
    c.asked("draft-" + std::to_string(requests));
    std::vector<std::vector<uint32_t>> rows;
    std::vector<mqb::engine::Run> runs;
    std::vector<mqb::engine::Keep> keeps;
    for (uint32_t q = 0; q < requests; ++q) {
      const mqb::draft_tree::DraftTree o = drafters.offer(source, q);
      rows.push_back({m.pending(q)});
      rows.back().append_range(o.ids);
    }
    uint32_t all = 0;
    for (uint32_t q = 0; q < requests; ++q) {
      runs.push_back({.request = q, .ids = rows[q]});
      keeps.push_back({.request = q, .rows = std::min<uint32_t>(2, uint32_t(rows[q].size())), .next = 9});
      all += uint32_t(rows[q].size());
    }
    m.step(c.list(ListRole::Step, all), runs);
    m.keep(keeps);
    m.settle(0);
    c.asked("round-" + std::to_string(requests));
  }
  drafters.unload(source);
}

// A pool that starts with a chat's first positions and borrows the others from the experts.
void lending(Copy& c) {
  mqb::engine::Conductor& m = c.conductor();
  const uint32_t start = c.ask.pool_pages, step = mistral5::family().pool_growth(c.ask, c.cards).step;
  CHECK(step != 0 && start % step == 0);
  uint32_t loans = 0;
  while (m.borrow_pages()) ++loans;
  CHECK_EQ(loans * step, c.copy->share(0).lends().pages);
  CHECK(loans > 0);
  CHECK_EQ(m.pool().total_now(), start + loans * step);
  steps(c);
  for (uint32_t q = 0; q < m.requests(); ++q) m.reset(q);
  for (uint32_t i = 0; i < loans; ++i) CHECK(m.give_back_pages());
  CHECK_EQ(m.pool().total_now(), start);
  std::printf("the pool: %u pages, %u loans of %u\n", start, loans, step);
}
}  // namespace

int main(int argc, char** argv) {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  for (const std::string_view value : {"-1", "nan", "inf", "2GB", "1e50"}) {
    const std::array<CopyAsk::Option, 1> options{{{"ram-gb", value}}};
    bool refused = false;
    try {
      (void)mistral5::model_of(nullptr, mistral5::nano(), {.options = options}, 1);
    } catch (const std::invalid_argument& e) {
      refused = std::string_view(e.what()).contains("--ram-gb");
    }
    CHECK(refused);
  }
  for (const uint32_t cards : {1u, 2u}) {
    for (const uint32_t length : {kLen, mistral5::nano().trained_max_len}) {
      const CopyAsk ask = settled(mistral5::family().info(), {.max_len = length, .requests = 1, .pool_pages = 64}, cards);
      const std::vector<size_t> room(cards, size_t(cards == 1 ? 12 : 24) << 30);
      const std::array<CopyAsk::Option, 1> cap{{{"ram-gb", "1.25"}}};
      CopyAsk limited = ask;
      limited.options = cap;
      auto m = mistral5::model_of(nullptr, mistral5::nano(), limited, cards);
      CHECK_EQ(m.ram_bytes, size_t(1250000000));
      CHECK(!mistral5::at_width(m, room, 0).fits);
      bool refused = false;
      try {
        (void)mistral5::settle(m, room, 0);
      } catch (const std::runtime_error& e) {
        refused = std::string_view(e.what()).contains("--ram-gb");
      }
      CHECK(refused);
      m = mistral5::model_of(nullptr, mistral5::nano(), ask, cards);
      CHECK(mistral5::at_width(m, room, 0).fits);
      CHECK(!mistral5::at_width(m, room, size_t(1) << 30).fits);
    }
  }
  if (argc > 1) out_dir = argv[1];
  for (const char* v : {"residual_streams_D3072", "experts_latent_prompt_E512_T10_L768_I2048", "head_rows_best_V131072",
                        "experts_latent_prompt_E512_T10_L768_I4096", "head_rows_best_V262144"})
    if (!std::filesystem::exists(kernels::path(v))) {
      std::printf("mistral5_card_test: SKIP, the build does not hold %s\n", v);
      return 77;
    }
  {
    Copy c({.max_len = kLen, .requests = 1, .pool_pages = 64}, size_t(12) << 30, 1);
    steps(c);
    chat(c);
    prompts(c);
  }
  constexpr size_t kRoom = size_t(32) << 30;
  for (const uint32_t cards : {1u, 2u}) {
    for (const uint32_t requests : {1u, 8u}) {
      Copy c({.max_len = kLen, .requests = requests, .pool_pages = 64, .drafter = mqb::speculation::kMtp, .draft_trees = true}, kRoom, cards);
      steps(c);
      chat(c);
      prompts(c);
      rounds(c);
    }
    if (!std::getenv("B70_EXPERTS_RESIDENT")) {   // the longest contexts; a placement a test gives lends nothing
      CopyAsk ask{.max_len = 1048576, .requests = 8 * cards, .pool_pages = 0};
      ask.pool_pages = 512;
      ask.pool_pages = mistral5::family().pool_growth(ask, cards).start;
      Copy c(ask, kRoom, cards);
      lending(c);
    }
  }
  std::printf("mistral5_card_test: steps, keeps, a chat, prompts, drafts and loans on one and two cards\n");
  return 0;
}
