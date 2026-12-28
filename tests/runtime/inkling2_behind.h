#pragma once
// Inkling's engines (one card's and tp's) as tests/runtime/behind_rounds.h drives them: a request's next id and drafts
// kept here, since a row step takes the ids themselves.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "loader/inkling2_loader.h"
#include "runtime/behind_rounds.h"
#include "runtime/inkling2/inkling2_engine.h"

namespace runtime::inkling2 {

template <class E>
struct Behind {
  struct Run {
    uint32_t slot, k;
  };
  E& e;
  std::vector<uint32_t> next = std::vector<uint32_t>(e.slots()), ids = {};

  void select(uint32_t s) { e.select(s); }
  void reset() { e.reset(); }
  const dflash::DFlashDraftOut& out(uint32_t s) {
    e.select(s);
    return e.draft_out();
  }
  void set_next(uint32_t id) {
    e.set_anchor(id);
    next[e.selected()] = id;
  }
  void verify_rows(const std::vector<Run>& runs) {
    std::vector<typename E::RowRun> rows;
    for (const Run& r : runs) {
      typename E::RowRun& x = rows.emplace_back(typename E::RowRun{r.slot, {next[r.slot]}});
      for (uint32_t j = 0; j < r.k; ++j) x.ids.push_back(out(r.slot).ids[j]);
    }
    const auto got = e.verify_rows(rows);
    ids.assign(got.begin(), got.end());
  }
  const uint32_t* rows_ids() const { return ids.data(); }
  void read_rows_logits_into(float* host, uint32_t r0, uint32_t) {
    e.read_row_logits(r0, {host, model::Inkling2Desc::vocab_used});
  }
  void commit(uint32_t j, uint32_t id, bool) {
    e.commit(j + 1);
    set_next(id);
  }
  void recommit(uint32_t j, uint32_t id) {
    e.recommit(j + 1);
    set_next(id);
  }
  bool draft_shut() const { return e.draft_shut(); }
  void draft_go() { e.draft_go(); }
  void draft_drop() { e.draft_drop(); }
  void draft_end() { e.draft_end(); }
  size_t state_bytes() const { return e.state_bytes(); }
  void save_state(void* host) { e.save_state(host); }
};

// Two requests at K 7, four at K 3 and eight at K 1 (a row step's 16 rows) over an engine of eight on `cards` cards.
template <class E>
int behind(E& engine, const model::DFlashDesc& d, uint32_t cards, const std::vector<std::vector<uint32_t>>& prompts,
           uint32_t chunk) {
  Behind<E> b{engine};
  // the drafter's rings end a saved state: K and V, whole on each card
  const size_t ring = size_t(cards) * 2 * d.layers * kDraftRing * d.kv_n() * 2;
  int bad = 0;
  for (const auto& [n, k] : {std::pair{2u, 7u}, {4u, 3u}, {8u, 1u}})
    bad += behind_rounds(
        b, n, {std::vector<uint32_t>(n, k)}, ring, model::Inkling2Desc::vocab_used,
        model::Inkling2Desc::vocab_used, [&](uint32_t s) { b.set_next(engine.prefill(prompts[s], chunk)); },
        [&](const std::vector<TapDrafter::DraftRun>& runs) {
          std::vector<typename E::DraftRun> v;
          for (const auto& r : runs) v.push_back({r.slot, b.next[r.slot], r.temperature, r.seed});
          engine.draft_rows(v);
        },
        [&](const std::vector<TapDrafter::DraftRun>& runs) { return engine.draft_behind(runs); },
        [&](uint32_t s) -> const dflash::DFlashDraftOut& { return b.out(s); });
  std::printf("inkling behind: %s\n", bad ? "FAILED" : "OK");
  return bad ? 1 : 0;
}

}  // namespace runtime::inkling2
