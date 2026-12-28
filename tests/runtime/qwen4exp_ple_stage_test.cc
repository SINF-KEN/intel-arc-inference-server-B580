// The n-gram rows of a verify step in the host's staging and a prompt's chunks' (runtime/qwen4exp/qwen4exp_ple_stage.h),
// over a test-written table and a reader whose every read is held back; no card.
//
// Seven drafts are read ahead, then a step of n rows begins. begin() returns while the reads are still held back - the
// step's lists are submitted then - whether every draft is verified or some were cut. finish() returns when rows
// 0 .. n - 1 have landed, the table's; a cut draft's read held back for longer does not hold it, and ends before its row
// is read into again. A step whose own rows are held back past the limit fails.
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "loader/qwen4exp_ple.h"
#include "loader/qwen4exp_ple_reader.h"
#include "qwen4exp_ple_file.h"
#include "runtime/qwen4exp/qwen4exp_ple_stage.h"

int main() {
  namespace fs = std::filesystem;
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
  model::Qwen4ExpDesc d = model::qwen4exp();
  d.ple_base = 500;
  const std::vector<uint64_t> p = loader::q4_ple_primes(d.ple_base, d.ple_heads, 0);
  const fs::path dir = fs::current_path() / ("qwen4exp_ple_stage_test_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  qwen4exp_ple_file::write_file(dir, p);
  {
    const loader::Q4PleHost h(dir.string());
    constexpr uint32_t kRows = 8;
    constexpr double kHeldMs = 400;
    const size_t row = runtime::qwen4exp::Q4PleStage::row_bytes(d);
    const auto rows_of = [&](const std::vector<uint8_t>& at, const runtime::qwen4exp::Q4PleStage& stage, uint32_t n) {
      std::vector<uint8_t> scale(4), want(d.ple_dim);
      for (uint32_t m = 0; m < n; ++m)
        for (uint32_t hd = 0; hd < d.ple_heads; ++hd) {
          h.read_row(hd, stage.staged_ids(m)[hd] - h.offsets[hd], reinterpret_cast<int8_t*>(want.data()), scale.data());
          CHECK(std::memcmp(at.data() + m * row + hd * d.ple_dim, want.data(), d.ple_dim) == 0);
        }
    };
    for (const uint32_t n : {8u, 7u, 4u, 1u}) {   // 7 drafts verified, then 6, 3 and none of them
      loader::Q4PleReader rd(h, 256, 4096);       // its row cache empty: every row is a read, a thread for each
      std::vector<uint8_t> at(kRows * row, 0xA5);
      runtime::qwen4exp::Q4PleStage stage(at.data(), rd, d, kRows);
      uint32_t toks[kRows];
      for (uint32_t i = 0; i < kRows; ++i) toks[i] = 1000 * n + 37 * i + 5;
      rd.set_read_delay_us(unsigned(kHeldMs * 1000));
      const Clock::time_point t0 = Clock::now();
      stage.ahead(100, toks, 1, n - 1);            // the drafts the step verifies
      std::this_thread::sleep_for(std::chrono::milliseconds(50));   // their reads have taken their delay
      rd.set_read_delay_us(unsigned(3 * kHeldMs * 1000));
      stage.ahead(100, toks, n, kRows - n);        // the drafts it cuts
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      rd.set_read_delay_us(unsigned(kHeldMs * 1000));
      stage.begin(100, toks, n);
      const double begun = ms(t0);
      stage.finish();
      const double landed = ms(t0);
      CHECK(begun < kHeldMs / 2);
      CHECK(landed >= kHeldMs && landed < 2 * kHeldMs);
      rows_of(at, stage, n);
      // the next step's drafts: the cut ones' reads have ended before their rows are read into
      rd.set_read_delay_us(0);
      uint32_t next[kRows];
      for (uint32_t i = 0; i < kRows; ++i) next[i] = 1000 * n + 41 * i + 500;
      stage.ahead(100 + n, next, 1, 7);
      const double again = ms(t0);
      if (n < kRows) CHECK(again >= 3 * kHeldMs);
      stage.begin(100 + n, next, kRows);
      stage.finish();
      rows_of(at, stage, kRows);
      std::printf("%u of 8 rows verified: begin returned after %.1f ms, finish after %.1f ms, the next reads after %.1f ms\n",
                  n, begun, landed, again);
    }
    // reads held back past the limit: finish() gives the step up then, naming the drive; the next step begins when they
    // have ended, its rows are the table's and stay so
    {
      constexpr double kLimitMs = 1000.0 * runtime::qwen4exp::Q4PleStage::kLimit.count(), kLateMs = kLimitMs + 1000;
      loader::Q4PleReader rd(h, 256, 4096);
      std::vector<uint8_t> at(kRows * row, 0xA5);
      runtime::qwen4exp::Q4PleStage stage(at.data(), rd, d, kRows);
      uint32_t toks[kRows], next[kRows];
      for (uint32_t i = 0; i < kRows; ++i) toks[i] = 53 * i + 9001, next[i] = 59 * i + 12001;
      rd.set_read_delay_us(unsigned(kLateMs * 1000));
      const Clock::time_point t0 = Clock::now();
      stage.ahead(100, toks, 2);     // row 2 read ahead, rows 0, 1 and 3 by the step
      stage.begin(100, toks, 4);
      std::string why;
      try {
        stage.finish();
      } catch (const std::exception& e) {
        why = e.what();
      }
      const double gave_up = ms(t0);
      CHECK(why.find("did not come from the drive within 2 s") != std::string::npos);
      CHECK(gave_up >= kLimitMs && gave_up < kLateMs);
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      rd.set_read_delay_us(0);
      stage.ahead(104, next, 2);
      const double again = ms(t0);
      CHECK(again >= kLateMs);
      stage.begin(104, next, 4);
      stage.finish();
      rows_of(at, stage, 4);
      const std::vector<uint8_t> then = at;
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      CHECK(at == then);
      std::printf("reads of %.0f ms: given up after %.1f ms, the next step's after %.1f ms; %s\n", kLateMs, gave_up, again,
                  why.c_str());
    }
    // what the reads ahead of a step's seven drafts take of the host's time, every row a read
    {
      loader::Q4PleReader rd(h, loader::kQ4PleReaderThreads, 64);
      std::vector<uint8_t> at(kRows * row);
      runtime::qwen4exp::Q4PleStage stage(at.data(), rd, d, kRows);
      std::vector<double> us;
      for (uint32_t k = 0; k < 400; ++k) {
        uint32_t toks[kRows];
        for (uint32_t i = 0; i < kRows; ++i) toks[i] = (7919 * k + 104729 * i) % d.vocab;
        const Clock::time_point t0 = Clock::now();
        stage.ahead(8 * k, toks, 1, 7);
        us.push_back(1000 * ms(t0));
        stage.begin(8 * k, toks, kRows);
        stage.finish();
      }
      std::nth_element(us.begin(), us.begin() + us.size() / 2, us.end());
      std::printf("the reads ahead of seven rows: %.1f us of the host's time, the median of %zu\n", us[us.size() / 2], us.size());
    }
  }
  // A prompt's chunks (Q4PleChunks), 512 positions each: hand() returns at once while the drive is fast, and once the rows
  // have landed when the chunk before took too long; rows that do not land within the limit after hand() fail the prompt,
  // and nothing is written into the slot once the chunks are gone.
  {
    d.ple_base = 60000;   // enough pages for a chunk's reads to say the drive's pace
    const std::vector<uint64_t> big = loader::q4_ple_primes(d.ple_base, d.ple_heads, 0);
    fs::create_directories(dir);
    qwen4exp_ple_file::write_file(dir, big);
    const loader::Q4PleHost h(dir.string());
    loader::Q4PleReader rd(h, 128, 64);
    std::vector<uint8_t> none(runtime::qwen4exp::Q4PleStage::row_bytes(d));
    runtime::qwen4exp::Q4PleStage stage(none.data(), rd, d, 1);
    constexpr uint32_t kC = 512;
    std::vector<uint8_t> slot(kC * runtime::qwen4exp::Q4PleStage::row_bytes(d));
    std::vector<uint32_t> ids(kC);
    uint32_t round = 0;
    struct Seen {
      double handed, landed;
      std::string err;
    };
    // `held_us`: each read's delay; 128 threads take 8,192 reads in 64 rounds of it
    const auto prompt = [&](unsigned held_us) {
      ++round;
      for (uint32_t i = 0; i < kC; ++i) ids[i] = (7919 * round + 104729 * i) % d.vocab;
      rd.set_read_delay_us(held_us);
      Seen s{};
      std::atomic<bool> signalled{false};
      const Clock::time_point t0 = Clock::now();
      {
        runtime::qwen4exp::Q4PleChunks chunks;
        const size_t k = chunks.start(stage, 0, ids.data(), 0, kC, slot.data(), [&] { signalled = true; });
        chunks.hand(k);
        s.handed = ms(t0);
        try {
          chunks.wait(k);
        } catch (const std::exception& e) {
          s.err = e.what();
        }
        s.landed = ms(t0);
        CHECK(signalled);
      }
      std::printf("a chunk, each read held back %.0f ms: handed after %.0f ms, over after %.0f ms, gone after %.0f ms%s%s\n",
                  held_us / 1e3, s.handed, s.landed, ms(t0), s.err.empty() ? "" : "; ", s.err.c_str());
      const std::vector<uint8_t> then = slot;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      CHECK(slot == then);
      return s;
    };
    const Seen fast = prompt(0);
    CHECK(fast.err.empty());
    const Seen first = prompt(25000);   // the first slow chunk: over a second, inside the limit
    CHECK(first.err.empty() && first.handed < 200 && first.landed > 1000);
    const Seen slow = prompt(50000);    // the host waits, for longer than the limit
    CHECK(slow.err.empty() && slow.handed > 2000);
    const Seen again = prompt(0);       // the pace is the last chunk's: this one is waited for, and fast
    CHECK(again.err.empty());
    const Seen late = prompt(60000);
    CHECK(late.handed < 200 && late.landed >= 2000 && late.landed < 3000);
    CHECK(late.err.find("did not come from the drive within 2 s") != std::string::npos);
    std::printf("%s\n", rd.line().c_str());
  }
  fs::remove_all(dir);
  std::printf("PASS\n");
  return 0;
}
