// host only: the live feature-byte charge survives allocation failure. The fake returns its rows by
// moving Decoded::features, so the first allocation after run() is the tracked vector object and the
// second is the shared_ptr control block. A retry at the exact feature-byte limit detects a charge
// left behind by either failure.
#include <atomic>
#include <cstdlib>
#include <new>
#include <vector>

#include "check.h"
#include "server/images.h"

namespace {

std::atomic<int> fail_after{-1};

void* allocate(size_t n) {
  const int remaining = fail_after.load(std::memory_order_relaxed);
  if (remaining == 0) throw std::bad_alloc();
  if (remaining > 0) fail_after.store(remaining - 1, std::memory_order_relaxed);
  if (void* p = std::malloc(n != 0 ? n : 1)) return p;
  throw std::bad_alloc();
}

}  // namespace

void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }

namespace {

class FakeVision final : public server::VisionIface {
 public:
  uint32_t pad_id() const override { return 1; }
  uint32_t merge() const override { return 2; }
  void limit_live(uint64_t bytes) { live_limit_ = bytes; }
  void fail_allocation(int allocation) { failure_allocation = allocation; }

 protected:
  Header header(const std::string&) override { return {1, 1, 1}; }
  Decoded decode(const std::string&) override {
    Decoded d;
    d.image.grid_t = 1;
    d.image.grid_h = d.image.grid_w = 2;
    d.features.assign(4, 0x3f80);  // one token, four bf16 words: eight accounted bytes
    return d;
  }
  std::vector<uint16_t> run(Decoded& d) override {
    if (failure_allocation >= 0) {
      fail_after.store(failure_allocation, std::memory_order_relaxed);
      failure_allocation = -1;
    }
    return std::move(d.features);
  }

 private:
  int failure_allocation = -1;
};

void check_failure(int allocation) {
  FakeVision vision;
  vision.limit_live(8);
  vision.fail_allocation(allocation);
  server::VisionIface::Probe probe;
  probe.key.fill(7);
  probe.bytes = 1;
  bool threw = false;
  try {
    (void)vision.encode("image", probe, [] { return false; });
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  CHECK(threw);
  fail_after.store(-1, std::memory_order_relaxed);
  const auto image = vision.encode("image", probe, [] { return false; });
  CHECK(image.features);
  CHECK_EQ(image.features->size(), size_t(4));
}

}  // namespace

int main() {
  check_failure(0);  // the tracked vector object cannot be allocated
  check_failure(1);  // its shared_ptr control block cannot be allocated
  std::printf("images_allocation_test ok\n");
  return 0;
}
