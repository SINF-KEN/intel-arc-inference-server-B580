// l0::SyncEventPool::arrivals on two cards: a list waits for the other card's rows by a word in its own card's memory.
//   the rows are there when the wait ends: rounds of rows with a new pattern each, both ways at once, over the same
//   buffers; the receiver copies what it sees behind its wait, and every round's copy holds that round's pattern
//   a crossing that never comes: the list stays waiting (its bound passes), release_arrivals() lets it end, and in the next
//   round it waits again until the other card's copy list has sent
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>
#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"

int main() {
  if (l0::Context::gpu_count() < 2) return 77;
  l0::Context c0(0u);
  l0::Context c1(c0, 1);
  if (!c0.can_access_peer(c1) || !c1.can_access_peer(c0)) return 77;
  l0::Context* const ctx[2] = {&c0, &c1};
  constexpr uint32_t kPasses = 3, kRounds = 400, kEvents = 10000;   // a round: [ready card 0 | card 1 | sent card 0 | card 1]
  constexpr size_t kBytes = size_t(2) << 20;
  l0::SyncEventPool pool(c0, {&c0, &c1}, kEvents);
  pool.arrivals({&c0, &c1});
  CHECK(pool.has_arrivals());

  std::vector<l0::CmdList> list, copy;
  std::vector<l0::Mem> out, in, seen;
  for (l0::Context* c : ctx) {
    list.push_back(l0::CmdList::immediate_async(*c));
    copy.push_back(l0::CmdList::immediate_copy(*c));
    out.emplace_back(*c, l0::MemKind::Device, kBytes);
    in.emplace_back(*c, l0::MemKind::Device, kBytes);
    seen.emplace_back(*c, l0::MemKind::Host, kRounds * 64);
  }
  const auto new_pass = [&] {   // every list idle
    for (uint32_t i = 0; i < kEvents; ++i) pool.host_reset(i);
    pool.next_round();
  };
  for (uint32_t pass = 0; pass < kPasses; ++pass) {   // the same words again, by the next round's number
    new_pass();
    const auto pattern = [&](uint32_t i, uint32_t r) { return 2 * (pass * kRounds + i) + r + 1; };
    for (uint32_t i = 0; i < kRounds; ++i) {
      for (uint32_t r = 0; r < 2; ++r) {
        list[r].fill(out[r].ptr(), pattern(i, r), kBytes);
        list[r].barrier_signal(pool.handle(4 * i + r));
        copy[r].wait_event(pool.handle(4 * i + r));
        copy[r].copy(in[1 - r].ptr(), out[r].ptr(), kBytes);
        l0::rows_left(copy[r], pool, r, 4 * i + 2 + r);
      }
      for (uint32_t r = 0; r < 2; ++r) {
        l0::wait_rows(list[r], pool, r, 4 * i + 2 + 1 - r);
        list[r].copy(seen[r].as<uint8_t>() + 64 * i, in[r].as<uint8_t>() + kBytes - 64, 64);   // the rows' last bytes
        l0::wait_rows(list[r], pool, r, 4 * i + 2 + r);   // its own have left: the next round writes over them
      }
    }
    for (uint32_t r = 0; r < 2; ++r) {
      CHECK(list[r].host_synchronize(uint64_t(20) * 1000000000));
      CHECK(copy[r].host_synchronize(uint64_t(20) * 1000000000));
      for (uint32_t i = 0; i < kRounds; ++i)
        for (uint32_t w = 0; w < 16; ++w) CHECK(seen[r].as<uint32_t>()[16 * i + w] == pattern(i, 1 - r));
    }
  }

  // Both engines of both cards behind lists that wait, the compute lists by words, the copy lists by events: all let go.
  {
    std::vector<l0::CmdList> many;
    new_pass();
    for (uint32_t r = 0; r < 2; ++r)
      for (uint32_t i = 0; i < 16; ++i)
        if (i % 2) {
          many.push_back(l0::CmdList::immediate_copy(*ctx[r]));
          many.back().wait_event(pool.handle(i));
        } else {
          many.push_back(l0::CmdList::immediate_async(*ctx[r]));
          l0::wait_rows(many.back(), pool, r, kEvents - 1 - i);
        }
    CHECK(!many.front().host_synchronize(200000000));
    for (uint32_t i = 0; i < kEvents; ++i) pool.host_signal(i);
    CHECK(pool.release_arrivals(uint64_t(4) * 1000000000));
    for (l0::CmdList& l : many) CHECK(l.host_synchronize(uint64_t(4) * 1000000000));
  }

  constexpr uint64_t kShort = 200000000;
  new_pass();
  l0::wait_rows(list[0], pool, 0, 3);
  CHECK(!list[0].host_synchronize(kShort));
  CHECK(pool.release_arrivals(uint64_t(5) * 1000000000));
  CHECK(list[0].host_synchronize(uint64_t(5) * 1000000000));
  new_pass();
  l0::wait_rows(list[0], pool, 0, 3);
  CHECK(!list[0].host_synchronize(kShort));
  l0::rows_left(copy[1], pool, 1, 3);
  CHECK(list[0].host_synchronize(uint64_t(5) * 1000000000));
  std::puts("rows behind words: every round's rows; a crossing that never comes is released");
}
