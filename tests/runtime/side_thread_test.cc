// runtime::SideThread::both (host only): card 1's call runs beside card 0's on a thread of its own, both have ended when
// it returns, what either throws comes out (card 0's before card 1's), and the thread serves the next call.
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>

#include "check.h"
#include "runtime/side_thread.h"

int main() {
  runtime::SideThread side;
  for (int turn = 0; turn < 3; ++turn) {
    std::thread::id at[2];
    std::atomic<int> in{0};
    side.both([&](uint32_t r) {
      at[r] = std::this_thread::get_id();
      ++in;
      in.notify_all();
      for (int n = in; n < 2; n = in) in.wait(n);   // passes only while the other call runs too
    });
    CHECK_EQ(in.load(), 2);
    CHECK(at[0] == std::this_thread::get_id() && at[1] != at[0]);

    const auto thrown = [&](bool zero, bool one) {
      std::atomic<int> ended{0};
      std::string what;
      try {
        side.both([&](uint32_t r) {
          ++ended;
          if (r == 0 ? zero : one) throw std::runtime_error(r == 0 ? "card 0" : "card 1");
        });
      } catch (const std::runtime_error& e) {
        what = e.what();
      }
      CHECK_EQ(ended.load(), 2);
      return what;
    };
    CHECK(thrown(false, true) == "card 1");
    CHECK(thrown(true, false) == "card 0");
    CHECK(thrown(true, true) == "card 0");
    CHECK(thrown(false, false).empty());
  }
  std::puts("side_thread_test OK");
  return 0;
}
