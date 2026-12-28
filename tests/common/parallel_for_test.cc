// common::parallel_for (src/common/parallel_for.h). Host only (glibc: the test stands in for pthread_create).
//   1. every index once, and the first exception rethrown after every thread has stopped;
//   2. a thread the system cannot start: the call goes on with the threads it has;
//   3. a ThreadBudget of 3 helpers shared by four calls at once: never more than 3 helpers and the 4 callers working.
#include <dlfcn.h>
#include <pthread.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "common/parallel_for.h"

namespace {
std::atomic<int> g_starts{0}, g_fail_from{1 << 30};   // the pthread_create calls from g_fail_from on fail
}  // namespace

extern "C" int pthread_create(pthread_t* t, const pthread_attr_t* attr, void* (*fn)(void*), void* arg) {
  using Create = int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
  static const Create real = reinterpret_cast<Create>(dlsym(RTLD_NEXT, "pthread_create"));
  if (g_starts++ >= g_fail_from) return EAGAIN;
  return real(t, attr, fn, arg);
}

int main() {
  {   // 1
    std::vector<std::atomic<int>> seen(1000);
    common::parallel_for(seen.size(), 8, [&](size_t i) { ++seen[i]; });
    for (const auto& s : seen) CHECK_EQ(s.load(), 1);
    bool threw = false;
    try {
      common::parallel_for(100, 8, [](size_t i) {
        if (i == 37) throw std::runtime_error("index 37");
      });
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()) == "index 37";
    }
    CHECK(threw);
  }
  {   // 2: the third thread cannot be started
    std::vector<std::atomic<int>> seen(1000);
    g_starts = 0;
    g_fail_from = 2;
    common::parallel_for(seen.size(), 8, [&](size_t i) { ++seen[i]; });
    g_fail_from = 1 << 30;
    for (const auto& s : seen) CHECK_EQ(s.load(), 1);
    CHECK_EQ(g_starts.load(), 3);   // two started, the third refused, no more tried
  }
  {   // 3
    common::ThreadBudget budget(3);
    std::atomic<int> working{0}, most{0};
    std::vector<std::thread> callers;
    for (int c = 0; c < 4; ++c)
      callers.emplace_back([&] {
        common::parallel_for(200, 16, [&](size_t) {
          const int now = ++working;
          for (int m = most; now > m && !most.compare_exchange_weak(m, now);) {
          }
          std::this_thread::sleep_for(std::chrono::microseconds(200));
          --working;
        }, &budget);
      });
    for (std::thread& t : callers) t.join();
    CHECK(most.load() <= 3 + 4);
    CHECK(most.load() > 4);   // the helpers ran
    CHECK_EQ(budget.take(100), 3u);   // every helper given back
  }
  std::printf("parallel_for: every index once, a thread that cannot start done without, a shared budget kept\n");
  return 0;
}
