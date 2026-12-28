#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <unordered_map>

// A submission rewrites where its command lists go on to at their end. A list submitted again while the card still runs
// it therefore leads the card past everything queued behind it, whose fences then say it ran. So a list goes to a queue
// again only once somebody has waited for its last submission, or for a later one of that queue: Queue::execute asks here
// and throws.
namespace l0 {

// A queue's submissions, numbered from 1: how many there were and the last one waited for. The queue runs them in order.
struct Submissions {
  std::atomic<uint64_t> made{0}, ended{0};
  void waited(uint64_t n) {
    for (uint64_t e = ended; e < n && !ended.compare_exchange_weak(e, n);) {
    }
  }
};

// Every closed list's last submission. One for the process: a list may go to one queue, then to another.
class ListsInFlight {
 public:
  void check(std::span<const void* const> lists) {
    const std::lock_guard lock(mu_);
    for (size_t i = 0; i < lists.size(); ++i) {
      const auto l = last_.find(lists[i]);
      if ((l != last_.end() && l->second.n > l->second.queue->ended) ||
          std::find(lists.begin(), lists.begin() + i, lists[i]) != lists.begin() + i)
        throw std::logic_error("l0::Queue::execute: a command list is submitted again before anything waited for its last "
                               "submission - the card would skip what is queued behind it");
    }
  }
  // the submission's number
  uint64_t submitted(const std::shared_ptr<Submissions>& queue, std::span<const void* const> lists) {
    const uint64_t n = ++queue->made;
    const std::lock_guard lock(mu_);
    for (const void* l : lists) last_[l] = {queue, n};
    return n;
  }
  void destroyed(const void* list) {
    const std::lock_guard lock(mu_);
    last_.erase(list);
  }

 private:
  struct Last {
    std::shared_ptr<Submissions> queue;
    uint64_t n = 0;
  };
  std::mutex mu_;
  std::unordered_map<const void*, Last> last_;
};
ListsInFlight& lists_in_flight();   // queue.cc

}  // namespace l0
