#pragma once
// Test engines written for one request (server::EngineIface) behind server::BatchEngineIface, a slot each: what
// server::Scheduler drives. One engine is a server of one request, several are a server of several requests whose rows
// run one after another.
//
// A slot's calls are those cli::SlotsEngineT makes on the slot's adapter for a request decoding alone: the prompt in the
// cut runtime::prefill_chunk_rows gives, the first id drawn and redrawn after its last chunk, the iteration the row
// asks for. Every call but a test's own comes from the scheduler's thread.
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "runtime/prefill_chunks.h"
#include "server/batch_engine.h"
#include "server/deps.h"

struct EngineSlots : server::BatchEngineIface {
  // `hooked`: the server's prefix cache is on, so a prompt is cut at its snapshot points (as cli::SlotsEngineT's).
  explicit EngineSlots(server::EngineIface& engine, bool hooked = false) : EngineSlots({&engine}, hooked) {}
  EngineSlots(std::initializer_list<server::EngineIface*> engines, bool hooked = false)
      : engines_(engines), masked_(engines.size()), hooked_(hooked) {}

  uint32_t chunk_cap = 2048;   // the most prompt ids one call takes
  bool propose = true;               // false: the engine's own drafter or head stays unused
  std::vector<uint32_t> call_ends;   // the position each prompt call left its slot at
  size_t most_rows = 0;              // the most requests one decode step carried

  uint32_t slots() override { return static_cast<uint32_t>(engines_.size()); }
  uint32_t max_len() override {
    uint32_t most = 0;
    for (server::EngineIface* e : engines_) most = std::max(most, e->max_len());
    return most;
  }
  uint32_t slot_max_len(uint32_t s) override { return on(s).max_len(); }
  uint32_t pos(uint32_t s) override { return on(s).pos(); }
  bool state_lost(uint32_t s) override { return on(s).state_lost(); }
  void reset(uint32_t s) override {
    masked_.at(s) = nullptr;
    on(s).reset();
  }
  void reset_to_load() override {
    for (server::EngineIface* e : engines_) e->reset_to_load();
  }
  void set_hooked(bool on) override { hooked_ = on; }
  void set_media(uint32_t s, std::shared_ptr<const runtime::PromptMedia> m) override { on(s).set_media(std::move(m)); }

  uint32_t prefill_cut(uint32_t s, uint32_t pos, uint32_t remaining) override {
    const uint32_t n = runtime::prefill_chunk_rows(pos, remaining, chunk_cap, hooked_, on(s).block(),
                                                   /*wide_stride=*/false, /*tail=*/0, /*grid=*/false);
    // the prompt's grid point, on the engine's own grid (a test's may be finer than the engines' 64)
    const uint64_t at = runtime::restore_grid_point(uint64_t(pos) + remaining, on(s).restore_grid());
    return hooked_ && at > pos ? uint32_t(std::min<uint64_t>(n, at - pos)) : n;
  }
  void prefill(const std::vector<Chunk>& chunks) override {
    for (const Chunk& c : chunks) {
      server::EngineIface& e = on(c.slot);
      const std::vector<uint32_t> ids(c.ids, c.ids + c.n);
      if (c.replay) e.ingest(ids);
      else e.prefill(ids);
      call_ends.push_back(e.pos());
      masked_.at(c.slot) = c.masked;
      if (!c.last) continue;
      if (c.head != nullptr) e.save_head(c.head);
      if (c.sampling != nullptr) (void)e.pending_id(*c.sampling);   // a request that samples draws its first id
      redraw(c.slot);
    }
  }
  std::optional<uint32_t> pending_id(uint32_t s, const server::Sampling& sampling) override {
    return on(s).pending_id(sampling);
  }

  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    std::vector<uint32_t> ids;
    most_rows = std::max(most_rows, rows.size());
    for (const Row& r : rows) {
      ids.push_back(on(r.slot).step(*r.sampling));
      redraw(r.slot);
    }
    return ids;
  }
  uint32_t spec_k() override { return propose ? on(0).mtp_k() : 0; }
  uint32_t verify_k() override { return on(0).verify_k(); }
  bool drafts_deepest() override { return on(0).drafts_deepest(); }
  bool mtp_lookup() override { return on(0).mtp_lookup(); }
  bool chooses_drafts() override { return on(0).chooses_drafts(); }
  uint32_t dflash_window() override { return on(0).dflash_window(); }
  uint32_t drafter_ring() override { return on(0).drafter_ring(); }
  uint32_t lookup_wide_k(uint32_t s) override { return on(s).lookup_wide_k(); }
  uint32_t lookup_deep_k(uint32_t s) override { return on(s).lookup_deep_k(); }
  void lookup_policy(uint32_t s, server::LookupInDFlashOptions& o) override { on(s).lookup_policy(o); }
  double round_cost(uint32_t s, uint32_t pos, uint32_t k) override { return on(s).round_cost(pos, k); }
  double verify_cost(uint32_t s, uint32_t pos, uint32_t rows) override { return on(s).verify_cost(pos, rows); }
  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    std::vector<std::vector<uint32_t>> runs;
    most_rows = std::max(most_rows, rows.size());
    for (const SpecRow& r : rows) {
      server::EngineIface& e = on(r.slot);
      if (r.lookup_cap != nullptr) *r.lookup_cap = e.lookup_cap(*r.sampling);
      if (r.dflash_lookup) runs.push_back(e.step_drafts_or_many(*r.sampling, r.k, *r.propose));
      else if (r.mtp_lookup)
        runs.push_back(e.step_drafts_or_confirmed(*r.sampling, r.k, *r.propose,
                                                  r.choose ? *r.choose : server::EngineIface::DraftChoice{},
                                                  r.confirm ? *r.confirm : server::EngineIface::LookupConfirm{}));
      else if (r.propose != nullptr) runs.push_back(e.step_drafts(*r.sampling, *r.propose));
      else if (r.choose != nullptr) runs.push_back(e.step_chosen(*r.sampling, r.k, *r.choose));
      else if (e.mtp_k() > 0) runs.push_back(e.step_many(*r.sampling, r.k));
      else runs.push_back({e.step(*r.sampling)});
      if (r.drafted != nullptr) *r.drafted = e.drafted(r.k);
      redraw(r.slot);
    }
    return runs;
  }
  void truncate_to(uint32_t s, uint32_t pos) override {
    on(s).truncate_to(pos);
    redraw(s);
  }
  bool redraws_banned() override { return on(0).redraws_banned(); }
  void redraw_banned(uint32_t s, const server::Sampling& masked) override {
    masked_.at(s) = &masked;
    redraw(s);
  }

  uint32_t block() override { return on(0).block(); }
  uint32_t restore_grid() override { return on(0).restore_grid(); }
  size_t state_bytes() override { return on(0).state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return on(0).kv_bytes(n); }
  uint64_t kv_form() override { return on(0).kv_form(); }
  uint64_t drafter_key() override { return on(0).drafter_key(); }
  size_t head_bytes() override { return on(0).head_bytes(); }
  void load_head(uint32_t s, const void* host, const server::Sampling& sampling, const server::Sampling* masked) override {
    on(s).load_head(host);
    (void)on(s).pending_id(sampling);
    masked_.at(s) = masked;
    redraw(s);
  }
  void save_state(uint32_t s, void* host) override { on(s).save_state(host); }
  void load_state(uint32_t s, const void* host, uint32_t pos) override { on(s).load_state(host, pos); }
  void save_kv(uint32_t s, uint32_t b, uint32_t e, void* host) override { on(s).save_kv(b, e, host); }
  void load_kv(uint32_t s, uint32_t b, uint32_t e, const void* host) override { on(s).load_kv(b, e, host); }

 private:
  server::EngineIface& on(uint32_t s) { return *engines_.at(s); }
  void redraw(uint32_t s) {
    if (masked_[s] != nullptr) on(s).redraw_banned(*masked_[s]);
  }
  std::vector<server::EngineIface*> engines_;
  std::vector<const server::Sampling*> masked_;   // the running request's mask, where the engine redraws banned ids
  bool hooked_;
};
