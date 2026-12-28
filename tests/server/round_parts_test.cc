// host only: a decode round's wall time split into its parts (common::RoundParts, B70_STEP_LOG).
//
//   R1  given times: each part gets the time until the next one begins, two cards' lists submitted together are one
//       wait, a submission outside the step stays in its caller's part, the line's text, and the parts add up to the
//       round. The next round starts where this one ended; after stop() it starts afresh.
//   R2  the engine's side on a thread: a commit inside the step takes its scope and gives the part back, one outside
//       it changes nothing, and with no round on the thread every call is a no-op.
//   R3  the scheduler over an engine that submits and waits as the engines do: one line a decode round, with drafts and
//       without, for several requests and for one; the parts of each line add up to its round and hold the engine's
//       waits. Without B70_STEP_LOG no line, no round on the engine's thread, and the same ids.
//   R4  each card stepping on its own (cli::ReplicaEngine): a card's lines carry its number, and the parts its own
//       thread measured add up with the scheduler's.
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "cli/replica_engine.h"
#include "common/round_parts.h"
#include "server/adaptive_k.h"
#include "server/mock.h"
#include "server/scheduler.h"

namespace {

using common::RoundCommit;
using common::RoundPart;
using common::RoundParts;
using common::RoundTimed;
using server::Finish;
using server::SchedRequest;
using server::Scheduler;
using server::SchedulerOptions;

void test_given_times() {
  const RoundParts::Clock::time_point t0{std::chrono::milliseconds(12345678)};
  const auto at = [&](double ms) {
    return t0 + std::chrono::duration_cast<RoundParts::Clock::duration>(std::chrono::duration<double, std::milli>(ms));
  };
  RoundParts r;
  r.begin(RoundPart::Grants, at(0));
  r.enter(RoundPart::Prompt, at(1));
  r.enter(RoundPart::Choose, at(1));
  r.enter(RoundPart::DraftBuild, at(3));
  r.submitting(at(4));   // card 0's layers, then card 1's head: two waits
  r.waiting(at(4.5));
  r.waiting(at(4.5));
  r.waited(at(6.5));
  r.submitting(at(7));
  r.waiting(at(7));
  r.waited(at(9));
  r.enter(RoundPart::VerifyBuild, at(10));
  r.submitting(at(12));   // both cards' lists, then both fences: one wait
  r.waiting(at(12.25));
  r.submitting(at(12.5));
  r.rows(at(12.75));   // the lists wait for the drive's rows until then
  r.waiting(at(13.75));
  r.waited(at(40));
  r.waiting(at(40));
  r.waited(at(41));
  r.enter(RoundPart::Accept, at(41.5));
  r.enter(RoundPart::Commit, at(42));
  r.submitting(at(42.25));   // a commit's own list
  r.waited(at(42.25));
  r.enter(RoundPart::Streams, at(42.5));
  r.submitting(at(43));      // a truncation's
  r.waited(at(43));
  r.enter(RoundPart::Ends, at(44));
  r.enter(RoundPart::Rest, at(45));
  CHECK_EQ(r.waits(0), 2u);
  CHECK_EQ(r.waits(1), 1u);
  CHECK_NEAR(r.ms(RoundPart::DraftWait), 4.0, 1e-9);
  CHECK_NEAR(r.ms(RoundPart::VerifyRows), 1.0, 1e-9);
  CHECK_NEAR(r.ms(RoundPart::VerifyWait), 27.5, 1e-9);
  r.drafts(7, 3, 2);
  r.drafts(3, 1, 1);
  r.planned(6, true);
  CHECK_EQ(r.end(16, at(45.5)),
           std::string("12345.678 round 45.50 ms 16 requests | grants 1.00 prompt 0.00 choose 2.00 | "
                       "draft 2 waits: build 1.00 submit 0.50 wait 4.00 read 1.50 | "
                       "verify 1 waits: build 2.00 submit 0.50 rows 1.00 wait 27.50 read 0.50 | "
                       "accept 0.50 commit 0.50 streams 1.50 ends 1.00 rest 0.50 | "
                       "drafts 10 checked 4 kept 3 most 3 planned 6 trees 1"));
  // the time between two rounds belongs to the later one
  r.begin(RoundPart::Grants, at(45.75));
  r.enter(RoundPart::Rest, at(46));
  CHECK_NEAR(r.total_ms(), 0.5, 1e-9);
  CHECK_NEAR(r.ms(RoundPart::Rest), 0.25, 1e-9);
  CHECK_NEAR(r.ms(RoundPart::Grants), 0.25, 1e-9);
  CHECK_EQ(r.waits(1), 0u);
  r.stop();
  r.begin(RoundPart::Grants, at(100));
  r.enter(RoundPart::Rest, at(101));
  CHECK_NEAR(r.total_ms(), 1.0, 1e-9);
  std::printf("R1 given times: the parts and their line\n");
}

void test_engine_side() {
  common::round_part(RoundPart::Streams);   // no round on this thread
  common::round_verify();
  common::round_rows();
  common::round_accept();
  { const RoundCommit c; }
  CHECK(common::round_parts == nullptr);
  RoundParts r;
  {
    const RoundTimed timed(&r);
    r.begin(RoundPart::DraftBuild);
    {
      const RoundCommit c;
      CHECK(r.part() == RoundPart::Commit);
      r.submitting();
      CHECK(r.part() == RoundPart::Commit);
      { const RoundCommit inner; }
      CHECK(r.part() == RoundPart::Commit);
    }
    CHECK(r.part() == RoundPart::DraftBuild);
    common::round_verify();
    CHECK(r.part() == RoundPart::VerifyBuild);
    common::round_accept();
    CHECK(r.part() == RoundPart::Accept);
    { const RoundCommit c; }
    CHECK(r.part() == RoundPart::Accept);
    common::round_part(RoundPart::Streams);   // the step is over
    {
      const RoundCommit c;
      CHECK(r.part() == RoundPart::Streams);
    }
    common::round_verify();
    CHECK(r.part() == RoundPart::Streams);
  }
  CHECK(common::round_parts == nullptr);
  std::printf("R2 the engine's side: commits in and out of the step, no round on the thread\n");
}

// What `run` writes to stderr (a failed CHECK inside it exits with its text in there: check outside).
std::string stderr_of(const std::function<void()>& run) {
  std::fflush(stderr);
  const int keep = dup(2);
  std::FILE* f = std::tmpfile();
  CHECK(keep >= 0 && f != nullptr);
  dup2(fileno(f), 2);
  run();
  std::fflush(stderr);
  dup2(keep, 2);
  close(keep);
  std::string s;
  std::rewind(f);
  char buf[4096];
  for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) != 0;) s.append(buf, n);
  std::fclose(f);
  return s;
}

struct Line {
  std::string card;      // "" or the card's number
  double round = 0;
  size_t requests = 0;
  std::map<std::string, double> ms;   // "draft wait", "streams", ...
};
std::vector<Line> rounds_of(const std::string& log) {
  std::vector<Line> out;
  std::istringstream lines(log);
  for (std::string text; std::getline(lines, text);) {
    if (text.find("step log: ") == std::string::npos || text.find(" round ") == std::string::npos) continue;
    Line l;
    std::string word, call;
    for (std::istringstream in(text); in >> word;) {
      if (word == "card") {
        in >> l.card;
      } else if (word == "round") {
        in >> l.round >> word >> l.requests;
      } else if (word == "draft" || word == "verify") {
        call = word + " ";
      } else if (word == "accept") {
        call.clear();
        in >> l.ms[word];
      } else if (word == "grants" || word == "prompt" || word == "choose" || word == "build" || word == "submit" || word == "rows" ||
                 word == "wait" || word == "read" || word == "commit" || word == "streams" || word == "ends" ||
                 word == "rest") {
        in >> l.ms[call + word];
      }
    }
    out.push_back(l);
  }
  return out;
}
void check_sum(const Line& l) {
  CHECK_EQ(l.ms.size(), common::kRoundParts);
  double sum = 0;
  for (const auto& [part, ms] : l.ms) {
    CHECK(ms >= 0);
    sum += ms;
  }
  CHECK_NEAR(sum, l.round, 0.005 * double(common::kRoundParts + 1) + 1e-6);   // each figure's rounding
}

// A submission and its wait, as l0::Queue and l0::Fence report them.
void card_pass(int ms) {
  if (common::round_parts) common::round_parts->submitting();
  if (common::round_parts) common::round_parts->waiting();
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
  if (common::round_parts) common::round_parts->waited();
}

struct PassEngine : MockBatchEngine {
  using MockBatchEngine::MockBatchEngine;
  size_t calls = 0;
  bool timed = false;
  void run_passes(bool drafts) {
    ++calls;
    timed = timed || common::round_parts != nullptr;
    if (drafts) card_pass(1);
    common::round_verify();
    card_pass(2);
    common::round_accept();
  }
  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    run_passes(true);
    return MockBatchEngine::step_spec(rows);
  }
  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    run_passes(false);
    return MockBatchEngine::step_batch(rows);
  }
};

struct Out {
  std::vector<uint32_t> ids;
  bool done = false;
};
SchedRequest request(uint32_t key, uint32_t max_tokens, Out& out) {
  SchedRequest r;
  r.prompt = {key};
  for (uint32_t i = 1; i < 9; ++i) r.prompt.push_back(5000 + key * 131 + i);
  r.max_tokens = max_tokens;
  r.on_token = [&out](uint32_t id) {
    out.ids.push_back(id);
    return true;
  };
  r.on_done = [&out](const Finish&) { out.done = true; };
  return r;
}
SchedulerOptions opts() {
  SchedulerOptions o;
  o.eos_ids = {248046};
  o.spec.max_k = 7;
  o.spec.cost = server::MtpCost::dflash(true, true);
  return o;
}
void drain(Scheduler& s) {
  long n = 0;
  while ((s.waiting() != 0 || s.active() != 0) && n++ < 100000)
    if (!s.tick()) std::this_thread::sleep_for(std::chrono::microseconds(100));
}

void test_scheduler() {
  for (const uint32_t spec : {7u, 0u})
    for (const size_t requests : {size_t(3), size_t(1)}) {
      std::vector<std::vector<uint32_t>> ids[2];
      for (const bool log : {false, true}) {
        if (log) setenv("B70_STEP_LOG", "1", 1);
        PassEngine e(4);
        e.spec = spec;
        std::vector<Out> out(requests);
        const std::string text = stderr_of([&] {
          Scheduler s(e, opts());
          for (size_t i = 0; i < requests; ++i) (void)s.submit(request(uint32_t(i) + 1, 12, out[i]));
          drain(s);
        });
        unsetenv("B70_STEP_LOG");
        for (const Out& o : out) {
          CHECK(o.done);
          ids[log].push_back(o.ids);
        }
        const std::vector<Line> lines = rounds_of(text);
        CHECK_EQ(e.timed, log);
        CHECK_EQ(lines.size(), log ? e.calls : size_t(0));
        for (const Line& l : lines) {
          check_sum(l);
          CHECK(l.card.empty());
          CHECK(l.requests >= 1 && l.requests <= requests);
          CHECK(l.ms.at("verify wait") >= 2.0);
          CHECK(spec == 0 ? l.ms.at("draft wait") == 0.0 : l.ms.at("draft wait") >= 1.0);
        }
      }
      CHECK(ids[0] == ids[1]);
    }
  std::printf("R3 the scheduler: a line a decode round, its parts add up; none without the log\n");
}

struct PassCard : MockEngine {
  std::vector<uint32_t> step_many(const server::Sampling& s, uint32_t k) override {
    card_pass(1);
    common::round_verify();
    card_pass(2);
    common::round_accept();
    return MockEngine::step_many(s, k);
  }
};

void test_cards() {
  PassCard cards[2];
  for (PassCard& c : cards) {
    for (uint32_t i = 0; i < 30; ++i) c.script.push_back(1000 + i);
    c.mtp = 3;
  }
  Out out[2];
  setenv("B70_STEP_LOG", "1", 1);
  const std::string text = stderr_of([&] {
    cli::ReplicaEngine e({{&cards[0], 8}, {&cards[1], 8}}, /*hooked=*/false, /*wide_stride=*/true);
    Scheduler s(e, opts());
    for (uint32_t i = 0; i < 2; ++i) (void)s.submit(request(i + 1, 24, out[i]));
    drain(s);
  });
  unsetenv("B70_STEP_LOG");
  CHECK(out[0].done && out[1].done);
  std::map<std::string, size_t> lines;
  for (const Line& l : rounds_of(text)) {
    check_sum(l);
    CHECK_EQ(l.requests, size_t(1));
    CHECK(l.ms.at("draft wait") >= 1.0 && l.ms.at("verify wait") >= 2.0);
    ++lines[l.card];
  }
  CHECK_EQ(lines.size(), size_t(2));
  CHECK_EQ(lines["0"], cards[0].burst_calls);
  CHECK_EQ(lines["1"], cards[1].burst_calls);
  std::printf("R4 each card its own rounds, timed across its thread and the scheduler's\n");
}

}  // namespace

int main() {
  unsetenv("B70_STEP_LOG");
  test_given_times();
  test_engine_side();
  test_scheduler();
  test_cards();
  return 0;
}
