#include "model/mistral5/plan.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <format>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "common/enum_reflect.h"
#include "model/mistral5/limits.h"
#include "model/mistral5/prompt.h"
#include "model/mistral5/taps.h"
#include "mqb/experts/host_room.h"
#include "mqb/experts/profile.h"
#include "mqb/fiber/ubers_meer_fiber.h"

namespace model::mistral5 {
namespace {

std::string dir(const Model& m) { return m.checkpoint ? m.checkpoint->dir() : std::string(); }

// The weights of a card with every expert on it, from the table over the checkpoint's headers: read once, since a start
// plans dozens of copies until one fits.
size_t weight_bytes(const Model& m, uint32_t rank) {
  static std::mutex mutex;
  static std::map<std::tuple<std::string, uint32_t, uint32_t, bool>, size_t> all;
  const std::lock_guard lock(mutex);
  size_t& n = all[{dir(m), rank, m.cards, m.dims.draft}];
  if (n == 0) {
    Weights w;
    const mqb::experts::Tier whole = mqb::experts::whole(m.dims.d.expert_blocks(), m.dims.d.experts.count);
    n = table_of(w, m.dims.d, m.dims.draft, whole, {rank, m.cards}, m.checkpoint).bytes(mqb::loader::Place::Card);
  }
  return n;
}
size_t expert_bytes(const Model& m) { return mqb::blocks::LatentExperts().bytes(m.dims.experts()).both(); }
size_t routed_bytes(const Model& m) { return expert_bytes(m) * m.dims.d.expert_blocks() * m.dims.d.experts.count; }

// What the plan of a card takes with every expert on it.
FamilyCard::Memory with_all(const Model& m, uint32_t rank) {
  const Dims s = m.of(rank);
  const Mistral5Desc& d = s.d;
  const uint32_t rows = m.step_rows();
  FamilyCard::Memory a;
  a.weights = weight_bytes(m, rank) + mqb::experts::table_bytes(d.expert_blocks() + (s.draft_here() ? 1 : 0), d.experts.count);
  a.kv = size_t(m.pool_pages) * mqb::mnemosyne::kKvPage * s.kv_row_bytes() + size_t(s.requests) * s.table_pages() * kU32;
  a.state = gs::bytes(state_sizes(s, rows)) + gs::bytes(StepSizes::of(s, rows)) + (s.draft ? DraftHead::bytes(s) : 0) + landing_bytes(m);
  a.scratch = Prompt::bytes(s);
  return a;
}
size_t total(const FamilyCard::Memory& a) { return a.weights + a.kv + a.state + a.scratch; }

mqb::experts::Budget budget(const Model& m, std::span<const size_t> bytes) {
  const Mistral5Desc& d = m.dims.d;
  mqb::experts::Budget b;
  b.experts = d.experts.count;
  b.first.assign(d.expert_blocks(), 0);
  const size_t each = expert_bytes(m), layers = d.expert_blocks(), routed = routed_bytes(m);
  b.read_routed = each * layers * d.experts.top;
  b.read_other = weight_bytes(m, 0) - routed;   // every other weight is read by every token
  for (uint32_t r = 0; r < m.cards; ++r) b.add(bytes[r], total(with_all(m, r)) - routed, each * layers, 0, each);
  return b;
}

struct Filling {
  const Model& m;
  size_t host_free;
  std::vector<uint32_t> routed = m.checkpoint ? mqb::experts::routing_profile(dir(m), m.dims.d.expert_blocks(), m.dims.d.experts.count)
                                              : std::vector<uint32_t>();
  std::string forced = mqb::experts::placement_given();
  const std::vector<uint32_t>* profile() const { return routed.empty() ? nullptr : &routed; }
  mqb::experts::Tier tier(const mqb::experts::Budget& b, uint32_t rank) const { return mqb::experts::fill(b, rank, profile(), forced); }
  size_t embedding() const { return size_t(m.dims.d.vocab) * m.dims.d.hidden * kBf16; }
  size_t in_host(const mqb::experts::Budget& b) const {
    size_t n = 0;
    for (uint32_t r = 0; r < m.cards; ++r) n += tier(b, r).host_bytes([&](uint32_t) { return expert_bytes(m); });
    return n;
  }
  bool holds(const mqb::experts::Budget& b) const {
    const size_t pinned = embedding() + in_host(b);
    return (!m.ram_bytes || pinned <= m.ram_bytes) && mqb::experts::host_fits(pinned, host_free);
  }
};

}  // namespace

size_t landing_bytes(const Model& m) {
  size_t n = 0;
  for (const LandingAsk& l : Crossings::ask(m.dims.d, m.step_rows(), m.dims.requests, m.dims.draft, m.cards).landings)
    n += mqb::fiber::UbersMeerFiber::mailbox_bytes(
        std::array{mqb::fiber::UbersMeerFiber::Box{"", l.rows, size_t(l.turns) * l.rows * l.row_bytes, l.counter_bytes, l.own_bytes}}, m.cards);
  return n;
}

Model model_of(std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const Mistral5Desc& d, const CopyAsk& ask, uint32_t cards) {
  Model m;
  m.checkpoint = std::move(checkpoint);
  m.cards = cards;
  m.pool_pages = ask.pool_pages;
  m.weights_cache = ask.weights_cache;
  m.host_experts = kMistral5.experts->host;
  for (const CopyAsk::Option& x : ask.options) {
    if (x.name == "ram-gb") {
      double gb = 0;
      const auto [end, ec] = std::from_chars(x.value.data(), x.value.data() + x.value.size(), gb);
      const double bytes = gb * 1e9;
      if (ec != std::errc{} || end != x.value.data() + x.value.size() || !(gb == 0 || (bytes >= 1 && bytes < double(SIZE_MAX))))
        throw std::invalid_argument("--ram-gb expects a non-negative number of decimal GB");
      m.ram_bytes = size_t(bytes);
    }
    if (x.name != "host-experts") continue;
    const auto v = common::enum_parse<mqb::experts::HostMode>(x.value);
    if (!v) throw std::invalid_argument(std::format("host-experts: '{}' is none of auto, gpu, cpu", x.value));
    m.host_experts = *v;
  }
  m.dims = {.d = d, .at = {0, cards}, .requests = ask.requests, .max_len = ask.max_len,
            .prompt_rows = ask.chunk_rows, .draft = mqb::speculation::wants_head(ask.drafter),
            .trees = ask.draft_trees};
  return m;
}

FamilyCard::Memory least(const Model& m, uint32_t rank) {
  FamilyCard::Memory a = with_all(m, rank);
  const size_t routed = routed_bytes(m), ring = mqb::experts::kAheadBuffers * mqb::experts::ahead_buffer(m.dims.d.experts.count, 0, expert_bytes(m));
  if (routed > ring) a.weights -= routed - ring, a.host = routed - ring;
  return a;
}

mqb::experts::Segment segment(const Model& m) {
  std::vector<std::vector<size_t>> cards;
  for (uint32_t r = 0; r < m.cards; ++r) {
    const Dims s = m.of(r);
    std::vector<size_t>& t = cards.emplace_back();
    const auto add = [&](const TokenAttention& a) {
      for (const size_t row : {a.kv_row(), a.scales_row(), size_t(s.d.index.dim), size_t(1)})
        if (row) t.push_back(row * mqb::mnemosyne::kKvPage);
    };
    for (uint32_t l = 0; l < s.sparse_layers(); ++l) add(Dims::kLayer);
    if (s.draft_here()) add(Dims::kDraftLayer);
  }
  return mqb::experts::segment_of(cards);
}

Settled settle(const Model& m, std::span<const size_t> bytes, size_t host_free) {
  const Filling f{m, host_free};
  mqb::experts::Budget b = budget(m, bytes);
  Settled s;
  // The K/V pool may grow into the experts' memory up to every request at its longest; experts leave the cards only for the
  // pages of one request at its longest and for every request's first positions.
  if (f.forced.empty() && kMistral5.experts->lends(mqb::experts::Memory::Pool)) {
    const mqb::experts::Segment seg = segment(m);
    const uint32_t longest = mqb::mnemosyne::kv_pages(m.dims.max_len);
    const uint32_t first = std::max(longest, mqb::experts::pages_first(m.dims.requests, m.dims.max_len));
    if (const uint32_t n = mqb::experts::loans(b, seg, m.pool_pages, m.dims.requests * longest, first,
                                               [&](const mqb::experts::Budget& left) { return f.holds(left); })) {
      s.segment = seg.pages;
      s.borrow = n;
      b = mqb::experts::with_segments(b, seg.bytes, n);
    }
  }
  for (uint32_t r = 0; r < m.cards; ++r) {
    if (b.cards[r].room.bytes == 0 && f.forced.empty())
      throw std::runtime_error(std::format("{}: card {} has {:.2f} GB for its share, less than the plan's least", kMistral5.name, r, bytes[r] / 1e9));
    s.tier.push_back(f.tier(b, r));
  }
  const size_t host = f.in_host(b);
  if (m.ram_bytes && f.embedding() + host > m.ram_bytes)
    throw std::runtime_error(std::format("Mistral 5 needs {} bytes of pinned host memory, above --ram-gb {}", f.embedding() + host, m.ram_bytes / 1e9));
  mqb::experts::check_host_fits(std::array{mqb::experts::Pinned{"the embedding", f.embedding()},
                                           mqb::experts::Pinned{"the experts that do not fit the cards", host}}, host_free);
  return s;
}

AtWidth at_width(const Model& m, std::span<const size_t> bytes, size_t host_free) {
  if (m.dims.prompt_rows > kPromptRowsMost) return {.fits = false};
  const Filling f{m, host_free};
  mqb::experts::Budget b = budget(m, bytes);
  AtWidth w{.fits = f.holds(b), .whole = mqb::experts::all_held(b)};
  for (const mqb::experts::Budget::Card& c : b.cards) w.fits = w.fits && c.room.bytes > 0;
  // a step beside the experts the idle prompt scratch holds
  if (kMistral5.experts->lends(mqb::experts::Memory::Prompt))
    for (uint32_t r = 0; r < m.cards; ++r)
      if (b.cards[r].room.bytes > 0) b.cards[r].room.bytes += Prompt::bytes(m.of(r));
  const std::vector<uint32_t>* const counts = f.profile();
  w.step_ms = mqb::experts::token_ms(b.read_other, b.read_routed,
                                     f.tier(b, 0).share(counts ? std::span<const uint32_t>(*counts) : std::span<const uint32_t>()), false);
  return w;
}

}  // namespace model::mistral5
