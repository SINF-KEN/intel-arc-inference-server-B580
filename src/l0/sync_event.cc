#include "l0/sync_event.h"
#include <algorithm>
#include <stdexcept>
#include "l0/error.h"
#include "l0/spin_wait.h"

namespace l0 {
SyncEvent::SyncEvent(Context& ctx, const std::vector<const Context*>& devices) {
  if (devices.empty()) throw std::runtime_error("l0::SyncEvent: no device to create the pool for");
  std::vector<ze_device_handle_t> devs;
  for (const Context* c : devices) {
    if (c->handle() != ctx.handle())
      throw std::runtime_error("l0::SyncEvent: every device must be a view of one context");
    devs.push_back(c->device());
  }
  ze_event_pool_desc_t pd{};
  pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
  // IPC: never exported, but compute-runtime (26.35 at least) converts a regular event
  // signalled on an in-order immediate list into a counter-based one - which the host cannot
  // signal (zeEventHostSignal -> UNSUPPORTED_FEATURE) and whose "signalled" is the list's
  // counter, not a write after the work before it. An IPC pool's events are created with that
  // conversion disabled, so this stays the plain event the header describes.
  pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_IPC;
  pd.count = 1;
  ZE_CHECK(zeEventPoolCreate(ctx.handle(), &pd, static_cast<uint32_t>(devs.size()), devs.data(),
                             &pool_));
  ze_event_desc_t ed{};
  ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
  ed.index = 0;
  ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
  ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
  const ze_result_t r = zeEventCreate(pool_, &ed, &e_);
  if (r != ZE_RESULT_SUCCESS) {
    zeEventPoolDestroy(pool_);
    pool_ = nullptr;
    ZE_CHECK(r);
  }
}

SyncEvent::~SyncEvent() {
  if (e_) zeEventDestroy(e_);
  if (pool_) zeEventPoolDestroy(pool_);
}

void SyncEvent::host_reset() { ZE_CHECK(zeEventHostReset(e_)); }
void SyncEvent::host_signal() { ZE_CHECK(zeEventHostSignal(e_)); }
bool SyncEvent::host_wait(uint64_t timeout_ns) const {
  const ze_result_t r =
      wait_in_pieces(timeout_ns, [&](uint64_t t) { return zeEventHostSynchronize(e_, t); });
  if (r == ZE_RESULT_NOT_READY) return false;
  check(r, "zeEventHostSynchronize");
  return true;
}

Gate::Gate(const std::vector<Context*>& cards)
    : e_(*cards.at(0), std::vector<const Context*>(cards.begin(), cards.end())) {
  for (Context* c : cards) {
    lists_.push_back(CmdList::regular(*c));
    lists_.back().wait_event(e_.handle());
    lists_.back().close();
    copies_.push_back(CmdList::immediate_copy(*c));
  }
}

void Gate::read(uint32_t card, void* host, const void* device, size_t bytes) {
  copies_.at(card).copy(host, device, bytes);
  copies_[card].host_synchronize();
}

SyncEventPool::SyncEventPool(Context& ctx, const std::vector<const Context*>& devices, uint32_t count) {
  if (devices.empty() || count == 0) throw std::runtime_error("l0::SyncEventPool: no device or no event");
  std::vector<ze_device_handle_t> devs;
  for (const Context* c : devices) {
    if (c->handle() != ctx.handle())
      throw std::runtime_error("l0::SyncEventPool: every device must be a view of one context");
    devs.push_back(c->device());
  }
  ze_event_pool_desc_t pd{};
  pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
  pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_IPC;   // SyncEvent's reason
  pd.count = count;
  ZE_CHECK(zeEventPoolCreate(ctx.handle(), &pd, static_cast<uint32_t>(devs.size()), devs.data(), &pool_));
  e_.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    ze_event_desc_t ed{};
    ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    ed.index = i;
    ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
    ze_event_handle_t e = nullptr;
    const ze_result_t r = zeEventCreate(pool_, &ed, &e);
    if (r != ZE_RESULT_SUCCESS) {
      for (ze_event_handle_t x : e_) zeEventDestroy(x);
      zeEventPoolDestroy(pool_);
      pool_ = nullptr;
      ZE_CHECK(r);
    }
    e_.push_back(e);
  }
}

namespace {
// compute-runtime's experimental calls; the loader's headers do not declare them
struct WaitOnMemoryDesc { uint32_t action, scope; };
struct WriteToMemoryDesc { uint32_t scope; };
constexpr uint32_t kAtLeast = 1u << 3;   // ZEX_WAIT_ON_MEMORY_FLAG_GREATER_THAN_EQUAL
using WaitOnMemory = ze_result_t (*)(ze_command_list_handle_t, WaitOnMemoryDesc*, void*, uint32_t, ze_event_handle_t);
using WriteToMemory = ze_result_t (*)(ze_command_list_handle_t, WriteToMemoryDesc*, void*, uint64_t);
WaitOnMemory wait_on_memory = nullptr;
WriteToMemory write_to_memory = nullptr;
}  // namespace

void SyncEventPool::arrivals(const std::vector<Context*>& cards) {
  if (has_arrivals()) return;
  const auto find = [&](const char* name, auto& fn) {
    return fn || zeDriverGetExtensionFunctionAddress(cards.at(0)->driver(), name, reinterpret_cast<void**>(&fn)) == ZE_RESULT_SUCCESS;
  };
  if (!find("zexCommandListAppendWaitOnMemory", wait_on_memory) || !find("zexCommandListAppendWriteToMemory", write_to_memory)) return;
  const size_t bytes = size_t(size()) * 8;
  round_words_ = std::make_unique<Mem>(*cards[0], MemKind::Host, bytes);
  std::fill_n(round_words_->as<uint64_t>(), size(), 0);
  for (Context* c : cards) {
    words_.emplace_back(*c, MemKind::Device, bytes);
    release_.push_back(CmdList::immediate_copy(*c));
    release_.back().copy(words_.back().ptr(), round_words_->ptr(), bytes);
    release_.back().host_synchronize();
  }
  for (Context* c : cards)
    for (Mem& m : words_) ZE_CHECK(zeContextMakeMemoryResident(c->handle(), c->device(), m.ptr(), bytes));
}
void SyncEventPool::arrive(ze_command_list_handle_t list, uint32_t at, uint32_t i) const {
  WriteToMemoryDesc d{0};
  ZE_CHECK(write_to_memory(list, &d, words_.at(at).as<uint64_t>() + i, round_));
}
void SyncEventPool::await(ze_command_list_handle_t list, uint32_t card, uint32_t i) const {
  WaitOnMemoryDesc d{kAtLeast, 0};
  ZE_CHECK(wait_on_memory(list, &d, words_.at(card).as<uint64_t>() + i, round_, nullptr));
}
void rows_left(CmdList& copy, const SyncEventPool& pool, uint32_t card, uint32_t i) {
  copy.barrier_signal(pool.handle(i));
  if (!pool.has_arrivals()) return;
  pool.arrive(copy.handle(), 1 - card, i);
  pool.arrive(copy.handle(), card, i);
}
void wait_rows(CmdList& list, const SyncEventPool& pool, uint32_t card, uint32_t i) {
  if (pool.has_arrivals()) pool.await(list.handle(), card, i);
  else list.wait_event(pool.handle(i));
}
bool SyncEventPool::release_arrivals(uint64_t timeout_ns) {
  if (!has_arrivals()) return true;
  std::fill_n(round_words_->as<uint64_t>(), size(), round_);
  for (size_t c = 0; c < words_.size(); ++c) release_[c].copy(words_[c].ptr(), round_words_->ptr(), words_[c].size());
  bool ok = true;
  for (CmdList& l : release_) ok = l.host_synchronize(timeout_ns) && ok;
  return ok;
}

SyncEventPool::~SyncEventPool() {
  for (ze_event_handle_t e : e_) zeEventDestroy(e);
  if (pool_) zeEventPoolDestroy(pool_);
}

void SyncEventPool::host_reset(uint32_t i) { ZE_CHECK(zeEventHostReset(e_.at(i))); }
void SyncEventPool::host_signal(uint32_t i) { ZE_CHECK(zeEventHostSignal(e_.at(i))); }
bool SyncEventPool::host_wait(uint32_t i, uint64_t timeout_ns) const {
  const ze_event_handle_t e = e_.at(i);
  const ze_result_t r = wait_in_pieces(timeout_ns, [&](uint64_t t) { return zeEventHostSynchronize(e, t); });
  if (r == ZE_RESULT_NOT_READY) return false;
  check(r, "zeEventHostSynchronize");
  return true;
}

bool SyncEventPool::signalled(uint32_t i) const {
  const ze_result_t r = zeEventQueryStatus(e_.at(i));
  if (r == ZE_RESULT_NOT_READY) return false;
  ZE_CHECK(r);
  return true;
}
}  // namespace l0
