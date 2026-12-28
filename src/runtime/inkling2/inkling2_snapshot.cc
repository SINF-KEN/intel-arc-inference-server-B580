// the prefix cache's snapshots of runtime::inkling2::Engine (inkling2_engine.h says what is stored).
#include <algorithm>
#include <cstring>
#include <iterator>
#include <optional>
#include <stdexcept>

#include "l0/cmdlist.h"
#include "runtime/inkling2/inkling2_engine.h"

namespace runtime::inkling2 {
namespace {
using D = model::Inkling2Desc;

// The window's reach back from the next position: its keys are [pos - (window - 1), pos].
constexpr uint32_t kStateRows = D::window - 1;

// Where each tensor's rows live. No default: a new SnapTensor must say how it is stored.
enum class Kind { WindowRing, Whole, Positioned };
Kind kind_of(SnapTensor t) {
  switch (t) {
    case SnapTensor::RingK:
    case SnapTensor::RingV: return Kind::WindowRing;
    case SnapTensor::ConvK:
    case SnapTensor::ConvV:
    case SnapTensor::ConvAttn:
    case SnapTensor::ConvMlp:
    case SnapTensor::DraftRingK:
    case SnapTensor::DraftRingV:
    case SnapTensor::DraftTap: return Kind::Whole;
    case SnapTensor::FullK:
    case SnapTensor::FullV:
    case SnapTensor::FullKScale:
    case SnapTensor::FullVScale:
    case SnapTensor::DraftFullK:
    case SnapTensor::DraftFullV: return Kind::Positioned;
  }
  throw std::logic_error("Inkling snapshot: an unknown tensor");
}

constexpr SnapTensor kTensors[] = {SnapTensor::FullK,      SnapTensor::FullV,      SnapTensor::FullKScale,
                                   SnapTensor::FullVScale, SnapTensor::RingK,      SnapTensor::RingV,
                                   SnapTensor::ConvK,      SnapTensor::ConvV,      SnapTensor::ConvAttn,
                                   SnapTensor::ConvMlp,    SnapTensor::DraftFullK, SnapTensor::DraftFullV,
                                   SnapTensor::DraftRingK, SnapTensor::DraftRingV, SnapTensor::DraftTap};
static_assert(std::size(kTensors) == size_t(SnapTensor::DraftTap) + 1, "every SnapTensor once, in order");

bool drafter_tensor(SnapTensor t) { return t >= SnapTensor::DraftFullK; }

}  // namespace

l0::Mem* Engine::snapshot_buffer(SnapTensor t) const {
  auto& b = const_cast<Buffers&>(buffers_);
  l0::Mem* m = drafter_tensor(t) ? gs::snapshot_buffer<l0::Mem, SnapTensor, DraftSizes>(b.draft, t)
                                 : gs::snapshot_buffer<l0::Mem, SnapTensor, PersistentSizes>(b.persistent, t);
  return m;   // null: not allocated here (the int8 scales under bf16, the drafter's without one)
}

std::vector<Engine::SnapRun> Engine::state_runs(uint32_t pos) const {
  std::vector<SnapRun> runs;
  for (const SnapTensor t : kTensors) {
    l0::Mem* m = snapshot_buffer(t);
    if (m == nullptr) continue;
    const Kind k = kind_of(t);
    // several requests: every state tensor is [request][the one-request layout], the selected request's part
    const size_t part = m->size() / slots(), own = cur_ * part;
    if (k == Kind::Whole) {
      runs.push_back({m, own, part, false});
    } else if (k == Kind::WindowRing) {
      const size_t row = tp_.kv_n() * sizeof(uint16_t), ring = size_t(kRing) * row;
      for (uint32_t s = 0; s < desc_.window_visits; ++s) {
        // Positions pos - kStateRows .. pos - 1, ascending, at ring slot q & (kRing - 1) (a position before 0 too:
        // its row is zero on the host, written back as zeros).
        for (int64_t q = int64_t(pos) - kStateRows; q < int64_t(pos);) {
          const uint32_t at = uint32_t(q) & (kRing - 1);
          int64_t stop = std::min<int64_t>(pos, q + (kRing - at));
          if (q < 0) stop = std::min<int64_t>(stop, 0);
          runs.push_back({m, own + s * ring + at * row, size_t(stop - q) * row, q < 0});
          q = stop;
        }
      }
    }
  }
  return runs;
}

std::vector<Engine::SnapRun> Engine::kv_runs(uint32_t begin, uint32_t end) const {
  std::vector<SnapRun> runs;
  if (begin == end) return runs;
  for (const SnapTensor t : kTensors) {
    l0::Mem* m = snapshot_buffer(t);
    if (m == nullptr || kind_of(t) != Kind::Positioned) continue;
    const uint32_t slots = drafter_tensor(t) ? 1 : desc_.full_visits;
    const size_t slot = m->size() / slots, row = slot / kv_rows_;
    for (uint32_t s = 0; s < slots; ++s) {
      if (!pool_) {
        runs.push_back({m, s * slot + begin * row, (end - begin) * row, false});
        continue;
      }
      for (uint32_t p = begin; p < end;) {   // several requests: the request's pages, a run a page
        const uint32_t n = std::min(end, (p / kKvPage + 1) * kKvPage) - p;
        const size_t at = size_t(pages_[size_t(cur_) * cap_pages_ + p / kKvPage]) * kKvPage + p % kKvPage;
        runs.push_back({m, s * slot + at * row, n * row, false});
        p += n;
      }
    }
  }
  return runs;
}

size_t Engine::shadow_image(SnapTensor t) const {
  size_t at = 0;
  for (const SnapTensor u : kTensors) {
    if (u == t) return at;
    const l0::Mem* m = snapshot_buffer(u);
    if (m && kind_of(u) != Kind::Positioned) at += m->size() / slots();   // one request's part (state_runs')
  }
  throw std::logic_error("Inkling snapshot: an unknown tensor");
}

void Engine::record_visit_shadow(l0::CmdList& list, uint32_t visit, uint32_t shadow) {
  const auto& mem = *buffers_.shadow.snapshot_shadow;
  auto* base = static_cast<std::byte*>(mem.ptr()) + shadow * (mem.size() / 2);
  // the selected request's part of each tensor (state_runs'), at the same offset in its image
  const auto copy = [&](SnapTensor t, size_t offset, size_t bytes) {
    const l0::Mem* m = snapshot_buffer(t);
    if (m)
      list.copy(base + shadow_image(t) + offset,
                static_cast<const std::byte*>(m->ptr()) + cur_ * (m->size() / slots()) + offset, bytes);
  };
  if (visit == D::visit_count) {   // the drafter's rings and taps, written last in the chunk
    for (const SnapTensor t : {SnapTensor::DraftRingK, SnapTensor::DraftRingV, SnapTensor::DraftTap})
      if (const l0::Mem* m = snapshot_buffer(t)) copy(t, 0, m->size() / slots());
    return;
  }
  const auto& v = desc_.visits[visit];
  const size_t kv = 3 * size_t(tp_.kv_n()) * sizeof(float);
  const size_t hidden = 3 * size_t(D::hidden) * sizeof(float);
  if (v.window) {
    const size_t ring = size_t(kRing) * tp_.kv_n() * sizeof(uint16_t);
    copy(SnapTensor::RingK, v.kv_slot * ring, ring);
    copy(SnapTensor::RingV, v.kv_slot * ring, ring);
  }
  copy(SnapTensor::ConvK, visit * kv, kv);
  copy(SnapTensor::ConvV, visit * kv, kv);
  copy(SnapTensor::ConvAttn, visit * hidden, hidden);
  copy(SnapTensor::ConvMlp, visit * hidden, hidden);
}

void Engine::record_state_shadow(l0::CmdList& list, uint32_t pos) {
  auto* to = static_cast<std::byte*>(buffers_.shadow.snapshot_shadow->ptr());
  for (const SnapRun& r : state_runs(pos)) {   // the host's layout: save_state copies the image in one order
    if (!r.zero) list.copy(to, static_cast<const std::byte*>(r.mem->ptr()) + r.offset, r.bytes);
    to += r.bytes;
  }
}

size_t Engine::state_bytes() const {
  size_t n = 0;
  for (const SnapRun& r : state_runs(0)) n += r.bytes;
  return n;
}

size_t Engine::kv_bytes(uint32_t positions) const {
  size_t n = 0;
  for (const SnapRun& r : kv_runs(0, positions)) n += r.bytes;
  return n;
}

l0::CmdList& Engine::snap_end() {
  if (!snap_end_) snap_end_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx_));
  return *snap_end_;
}

l0::CmdList& Engine::snap_rows() {
  if (!snap_rows_) snap_rows_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx_));
  return *snap_rows_;
}

void Engine::snap_beside_wait() {
  if (snap_end_) snap_end_->host_synchronize();
  if (snap_rows_) snap_rows_->host_synchronize();
  if (kv_store_) kv_store_->host_synchronize();   // a prompt call's own (overlap_kv_), where it failed before their end
}

void Engine::snap_state_wait() {
  for (const SnapTensor t : kTensors)
    if (drafter_tensor(t) && kind_of(t) == Kind::Positioned && snapshot_buffer(t) != nullptr)
      return snap_beside_wait();   // the MTP head's rows: the next call may rewrite the last
  if (snap_end_) snap_end_->host_synchronize();
}

bool Engine::snap_beside_done() {
  return (!snap_end_ || snap_end_->host_synchronize(0)) && (!snap_rows_ || snap_rows_->host_synchronize(0));
}

void Engine::save_state(void* host) {
  queue_.synchronize();
  if (pool_) flush_rows();
  // The copy engine: faster than the compute engine for the window rings' device-to-host runs.
  l0::CmdList& list = snap_end();
  auto* h = static_cast<std::byte*>(host);
  // inside a mid-prompt hook: the block end's image (record_state_shadow), in the host's layout
  const std::byte* image = shadow_ ? static_cast<const std::byte*>(buffers_.shadow.snapshot_shadow->ptr()) : nullptr;
  for (const SnapRun& r : state_runs(committed_)) {
    const std::byte* from = image ? image : static_cast<const std::byte*>(r.mem->ptr()) + r.offset;
    if (r.zero) std::memset(h, 0, r.bytes);   // positions before 0: never read
    else list.copy(h, from, r.bytes);
    h += r.bytes;
    if (image) image += r.bytes;
  }
  if (!snap_beside_) list.host_synchronize();
}

void Engine::load_state(const void* host, uint32_t pos) {
  queue_.synchronize();
  if (pool_) {
    drop_row_run();   // its rows of the last row step are dropped: a commit of none (as reset())
    flush_rows();
  }
  auto list = l0::CmdList::immediate_async(ctx_);
  const auto* h = static_cast<const std::byte*>(host);
  for (const SnapRun& r : state_runs(pos)) {
    auto* to = static_cast<std::byte*>(r.mem->ptr()) + r.offset;
    if (r.zero) list.fill(to, 0, r.bytes);   // positions before 0: zeros, written on the card
    else list.copy(to, h, r.bytes);
    h += r.bytes;
  }
  list.host_synchronize();
  committed_ = ctrl_->pos = pos;
  ctrl_->n_active = 0;
  pending_ = 0;
  prefill_logits_ = false;
  written_ = std::max(written_, pos);
}

void Engine::save_kv(uint32_t begin, uint32_t end, void* host) {
  queue_.synchronize();
  if (pool_) flush_rows();
  if (overlap_kv_ && !kv_store_) kv_store_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx_));
  l0::CmdList& list = overlap_kv_ ? *kv_store_ : snap_rows();
  auto* h = static_cast<std::byte*>(host);
  for (const SnapRun& r : kv_runs(begin, end)) {
    list.copy(h, static_cast<const std::byte*>(r.mem->ptr()) + r.offset, r.bytes);
    h += r.bytes;
  }
  if (!overlap_kv_ && !snap_beside_) list.host_synchronize();
}

void Engine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  queue_.synchronize();
  if (pool_) {
    flush_rows();
    need_pages(end, "load_kv", begin);   // a shared page the restore writes made its own
  }
  auto list = l0::CmdList::immediate_async(ctx_);
  const auto* h = static_cast<const std::byte*>(host);
  for (const SnapRun& r : kv_runs(begin, end)) {
    list.copy(static_cast<std::byte*>(r.mem->ptr()) + r.offset, h, r.bytes);
    h += r.bytes;
  }
  list.host_synchronize();
  written_ = std::max(written_, end);
}

}  // namespace runtime::inkling2
