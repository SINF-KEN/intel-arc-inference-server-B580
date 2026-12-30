#include "model/mistral5/share.h"
#include "mqb/blocks/top_logits.h"

#include <stdexcept>

namespace model::mistral5 {

using mqb::mnemosyne::kKvPage;

uint32_t score_stride(uint32_t reach, uint32_t max_len) {
  const auto whole = [](uint64_t n) { return uint32_t((n + TokenAttention::kSlice - 1) / TokenAttention::kSlice * TokenAttention::kSlice); };
  uint64_t stride = 4 * uint64_t(TokenAttention::kSlice);
  while (stride < reach) stride *= 2;
  return whole(std::min<uint64_t>(stride, std::max(reach, max_len)));
}

StateSizes state_sizes(const Dims& s, uint32_t rows) {
  const mqb::blocks::DeltaProduct g = s.delta();
  const size_t blocks = size_t(s.requests) * s.d.delta_blocks();
  return {.delta = blocks * g.state_bytes(), .kept = blocks * g.kept_bytes(),
          .hidden = s.draft_here() ? size_t(s.requests + rows) * s.d.hidden * kBf16 : 0};
}

StepSizes StepSizes::of(const Dims& s, uint32_t rows) {
  using mqb::blocks::LatentExperts;
  const Mistral5Desc& d = s.d;
  const mqb::blocks::DeltaProduct g = s.delta();
  const size_t R = rows, H = d.hidden, L = d.experts.hidden, T = d.experts.top, kept = R * d.delta_blocks();
  const bool sparse = s.sparse_layers() != 0 || s.draft_here();
  const size_t inter = s.draft_here() ? d.experts.inter : s.experts().inter;
  const uint32_t stride = score_stride(s.max_len, s.max_len);
  StepSizes z;
  z.words = sizeof(mqb::blocks::StepWords);
  z.keep = sizeof(KeepRows);
  z.behind = s.draft_here() ? sizeof(mqb::blocks::BehindWords) : 0;
  z.best = R * 16;
  z.streams = R * d.streams * H * kBf16;
  z.mixer_in = R * H * kBf16;
  z.mixer_fp8 = z.index_in = sparse ? R * H * kBf16 : 0;
  z.feed_in = z.experts_in = R * H * kBf16;
  z.y = R * std::max(g.outputs(), sparse ? TokenAttention::kProducts : 0) * kF32;
  z.gates = R * std::max(g.gates(), sparse ? TokenAttention::kKeyProducts : 0) * kF32;
  z.raw = kept * g.raw_row();
  z.mixed = kept * g.mixed_row();
  z.decay = kept * g.gate_row();
  z.walked = R * g.out() * kBf16;
  z.mixer_out = R * std::max(g.out(), sparse ? d.q_n() : 0) * kBf16;
  if (sparse) {
    z.index_y = R * d.index.heads * d.index.dim * kF32;
    z.index_q = R * d.index.heads * d.index.dim * kBf16;
    z.index_w = R * d.index.heads * kF32;
    z.q = R * d.q_n() * kBf16;
    z.scores = R * stride * kF32;
    z.hist = R * TokenAttention::kHistRow;
    z.counts = R * TokenAttention::counts_row(stride);
    z.lists = R * TokenAttention::kListRow;
  }
  const size_t between = std::max({s.dense_inter(), s.shared_inter(), s.draft_here() ? std::max(d.experts.shared_inter, 2 * d.hidden) : 0u});
  z.inner = R * between * kF32;
  z.inner_in = R * between * kBf16;
  z.part = z.more = R * H * kF32;
  z.router = R * s.router_n() * kF32;
  z.latent = z.latent_out = R * L * kBf16;
  z.route = R * mqb::blocks::ExpertStep::kRouteWords * kU32;
  z.plan = LatentExperts::kPlanBytes;
  z.expert_inner = R * T * inter * kBf16;
  z.expert_parts = std::max(R * T * L * kF32, mqb::blocks::TopLogits::scratch_bytes(s.vocab(), rows));
  z.logits = R * s.vocab() * kF32;
  z.best_parts = R * (s.vocab() / 1024) * 16;
  return z;
}

Share::Share(l0::Context& ctx, const Dims& dims, uint32_t rows)
    : s(dims), rows(rows), ctx(ctx), kernels(ctx, dims.at.cards > 1), now(l0::CmdList::immediate(ctx)) {
  const auto card = [](std::string_view) { return l0::MemKind::Device; };
  gs::allocate<l0::Mem>(ctx, state, state_sizes(s, rows), card);
  gs::allocate<l0::Mem>(ctx, step, StepSizes::of(s, rows), card);
  gs::zero<l0::Mem, StateSizes>(state, [&](l0::Mem& m) { now.fill(m.ptr(), 0u, m.size()); });
}

mqb::blocks::DeltaProduct::Memory Share::delta_memory(uint32_t delta_at) const {
  const size_t block = size_t(delta_at) * s.requests;
  return {at(state.delta, block * s.delta().state_bytes()), at(state.kept, block * s.delta().kept_bytes())};
}

mqb::blocks::DeltaProduct::Rows Share::delta_rows(uint32_t delta_at) const {
  const size_t row = size_t(delta_at) * rows;
  return {at(step.raw, row * s.delta().raw_row()), at(step.mixed, row * s.delta().mixed_row()), at(step.decay, row * s.delta().gate_row())};
}

std::vector<mqb::speculation::CardRows> Share::state_rows() const {
  using mqb::speculation::CardRows;
  std::vector<CardRows> r;
  const mqb::blocks::DeltaProduct g = s.delta();
  for (uint32_t b = 0; b < s.d.delta_blocks(); ++b) {
    const auto m = delta_memory(b);
    r.push_back({.base = static_cast<uint8_t*>(m.state), .row_bytes = g.state_bytes()});
    r.push_back({.base = static_cast<uint8_t*>(m.kept), .row_bytes = g.kept_bytes()});
  }
  if (s.draft)
    r.push_back({.base = static_cast<uint8_t*>(at(state.hidden)), .row_bytes = size_t(s.d.hidden) * kBf16, .holds = CardRows::Holds::Alone});
  return r;
}

size_t Share::state_piece(const mqb::speculation::CardRows& t, uint32_t request, size_t at,
                          std::vector<mqb::mnemosyne::CopyPiece>& out) const {
  const bool alone = t.holds == mqb::speculation::CardRows::Holds::Alone;
  if (t.base && alone) out.push_back({.card = s.at.rank, .dev = t.base + request * t.row_bytes, .at = at, .row_bytes = t.row_bytes});
  else if (t.base) out.push_back(mqb::speculation::share_piece(s.at, t, request, 1, at, 0));
  return at + (alone ? 1 : s.at.cards) * t.row_bytes;
}

size_t Share::state_bytes() const {
  size_t n = 0;
  std::vector<mqb::mnemosyne::CopyPiece> none;
  for (const mqb::speculation::CardRows& t : state_rows()) n = state_piece(t, 0, n, none);
  return n;
}

std::vector<mqb::speculation::CardRows> Share::paged() const {
  using mqb::speculation::CardRows;
  std::vector<CardRows> r;
  for (size_t l = 0; l < pool.size(); ++l) {
    const bool draft = l >= s.d.sparse_blocks();   // its next call writes the last position's again
    const TokenAttention a = draft ? Dims::kDraftLayer : Dims::kLayer;
    const auto add = [&](const std::unique_ptr<l0::Mem>& m, size_t row, uint32_t turned) {
      if (row) r.push_back({.base = m ? m->as<uint8_t>() : nullptr, .row_bytes = row, .holds = CardRows::Holds::Alone, .rewritten = draft, .turned = turned});
    };
    // the keys lie in tiles of sixteen positions (kernels/sparse_attention/tokens.cl)
    add(pool[l].kv, a.kv_row(), 1);
    add(pool[l].kv_scales, a.scales_row(), 1);
    add(pool[l].keys, s.d.index.dim, 16);
    add(pool[l].key_scales, 1, 1);
  }
  return r;
}

CrossingAsk Crossings::ask(const Mistral5Desc& d, uint32_t rows, uint32_t requests, bool draft, uint32_t cards) {
  if (cards == 1) return {};
  CrossingAsk a;
  a.landings.push_back({.rows = rows, .turns = 2, .row_bytes = size_t(d.hidden) * kF32});
  a.landings.push_back({.rows = rows, .turns = 1, .row_bytes = size_t(d.experts.hidden) * kF32});
  if (draft) {
    a.landings.push_back({.rows = requests, .turns = 1, .row_bytes = size_t(d.hidden) * kBf16});
    a.events = 1;
  }
  return a;
}

}  // namespace model::mistral5
