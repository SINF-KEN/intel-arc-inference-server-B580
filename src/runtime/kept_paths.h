#pragma once
// KeptPaths moves the rows of a draft tree's kept path (RowMover, row_moves.h) over Qwen3.8's caches on one card: the
// pending delta-net rows, the conv ring, the attention layers' K and V (and their int8 scales) and the drafter's taps.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/row_moves.h"

namespace runtime {

class KeptPaths {
 public:
  // Where one card's rows lie. pend: every request's pending rows, `pend_each` bytes apart; ring: request 0's conv ring,
  // rings: the others' one after another (null: none); taps: the row lists' (null: no drafter).
  struct Buffers {
    uint8_t* pend = nullptr;
    size_t pend_each = 0;
    uint8_t *ring = nullptr, *rings = nullptr;
    size_t ring_bytes = 0;
    uint8_t* taps = nullptr;
    size_t tap_row = 0;
    KvLayout kv;
    void *kv_k = nullptr, *kv_v = nullptr;
  };
  // The parts of the caches a kept row has a row in, and the bytes of a row in each: host arithmetic. kRing is request
  // 0's conv ring, kRings the others'.
  enum Part : uint32_t { kPendK, kPendV, kPendS, kRing, kRings, kTaps, kKv, kKvScales };
  static constexpr size_t kPendRows = 64;   // gdn_step.cl's PR: the rows a parity holds
  struct Rows {
    size_t pend_layer, parity, pend_each;   // a layer's pending rows, every layer's, and both parities of a request
    size_t kf, v, s;                        // a pending row's k rows, v rows, and decay and beta
    size_t ring_row, ring_bytes, tap_row, kv_row, kv_scales;
    size_t pend_v() const { return kPendRows * kf; }          // where a layer's v rows start,
    size_t pend_s() const { return kPendRows * (kf + v); }    // and its decay and beta
  };
  static Rows rows_of(const model::ModelDesc& d, size_t pend_each, size_t ring_bytes, size_t tap_row, const KvLayout& kv);
  // Where row i of request `slot`'s run is, in bytes from the part's first row of a layer: a run whose anchor stood at
  // `pos` on row `row0` of its list, `parity` the pending rows' the list wrote, `kv_row` the cache row of position pos + i.
  static uint64_t place(const Rows& r, Part part, uint32_t slot, uint32_t i, uint32_t pos, uint32_t row0, uint32_t parity,
                        uint32_t kv_row);

  KeptPaths(l0::Context& ctx, const model::ModelDesc& d, const Buffers& b);
  // Request `slot`'s kept rows path[0] = 0, path[d] the row at depth d, of a tree whose anchor stood at `pos` on row `row0`
  // of its list; `parity`: the pending rows' the list wrote; kv_row(p): the cache row of the request's position p.
  void add(uint32_t slot, std::span<const uint8_t> path, uint32_t pos, uint32_t row0, uint32_t parity,
           const std::function<uint32_t(uint32_t)>& kv_row);
  RowMover& moves() { return moves_; }

 private:
  RowMover moves_;
  Rows rows_;
  std::vector<std::pair<Part, uint32_t>> kinds_;   // the parts there are, each the mover's kind
};

}  // namespace runtime
