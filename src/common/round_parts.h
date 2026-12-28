#pragma once
// Where a decode round's wall time goes (B70_STEP_LOG): one clock that always runs on exactly one part, so the parts
// add up to the round whatever happens in between.
//
// The scheduler begins a round and names its own parts (admissions, the prompt call, the drafts' count, the tokens
// handed out); the code below it names the rest without knowing who measures: the engines say where a verify begins
// (round_verify) and what is a deferred commit (RoundCommit), l0::Queue and l0::Fence say when lists are submitted and
// waited for. All of them go through `round_parts`, a pointer of the calling thread: null (the default) is one test
// and no clock read. A round belongs to one thread at a time; a card's own thread takes it over with RoundTimed.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <print>
#include <span>
#include <string>
#include <string_view>

namespace common {

enum class RoundPart : uint8_t {
  Grants,         // cancellations and admissions
  Prompt,         // the prompt call beside the round, its snapshots
  Choose,         // each request's K, the deal of the row budget, the KV pages the rows write
  // the engine's step: a draft call and a verify call, each its host work before the submission, the submission, the
  // wait for its fence, and the host work on what came back (between two passes of one call too)
  DraftBuild, DraftSubmit, DraftWait, DraftRead,
  VerifyBuild, VerifySubmit, VerifyWait, VerifyRead,
  VerifyRows,     // the lists are on the cards and wait for the host: the n-gram rows still coming from the drive
  Accept,         // the drafts kept or rejected (a sampled row's draw, and the logits only it reads)
  Commit,         // the last round's deferred commits, and what they submit on their own
  Streams,        // each kept id through its request's rules: policy, prefix cache, text, tool calls, the stream's queue
  Ends,           // the requests that end (their snapshots) and the ids the server writes itself
  Rest,           // everything else of the tick
};
inline constexpr size_t kRoundParts = size_t(RoundPart::Rest) + 1;

class RoundParts {
 public:
  using Clock = std::chrono::steady_clock;

  // A round's first part: the clock goes on from the last round's end, or starts here when it stood still.
  void begin(RoundPart p, Clock::time_point now = Clock::now()) {
    if (!on_) {
      clear(now);
      on_ = true;
    }
    enter(p, now);
  }
  void enter(RoundPart p, Clock::time_point now = Clock::now()) {
    ms_[size_t(part_)] += std::chrono::duration<double, std::milli>(now - at_).count();
    part_ = p;
    at_ = now;
  }
  // No round follows this one directly (nothing decodes): the next begin() starts afresh.
  void stop() { on_ = false; }
  // The round's line, and the next round from here on.
  std::string end(size_t requests, Clock::time_point now = Clock::now()) {
    enter(RoundPart::Rest, now);
    const auto ms = [&](RoundPart p) { return this->ms(p); };
    using enum RoundPart;
    std::string s = std::format(
        "{:.3f} round {:.2f} ms {:d} requests | grants {:.2f} prompt {:.2f} choose {:.2f} | "
        "draft {:d} waits: build {:.2f} submit {:.2f} wait {:.2f} read {:.2f} | "
        "verify {:d} waits: build {:.2f} submit {:.2f} rows {:.2f} wait {:.2f} read {:.2f} | "
        "accept {:.2f} commit {:.2f} streams {:.2f} ends {:.2f} rest {:.2f} | "
        "drafts {:d} checked {:d} kept {:d} most {:d} planned {:d} trees {:d}",
        std::chrono::duration<double>(start_.time_since_epoch()).count(), total_ms(), requests, ms(Grants), ms(Prompt),
        ms(Choose), waits_[0], ms(DraftBuild), ms(DraftSubmit), ms(DraftWait), ms(DraftRead), waits_[1],
        ms(VerifyBuild), ms(VerifySubmit), ms(VerifyRows), ms(VerifyWait), ms(VerifyRead), ms(Accept), ms(Commit),
        ms(Streams), ms(Ends), ms(Rest), drafts_[0], drafts_[1], drafts_[2], drafts_[3],
        planned_[0], planned_[1]);
    clear(now);
    return s;
  }

  // A request's drafts in the round: dealt to it, checked (after the cut) and kept; the line has their sums and the most
  // one request had checked - with the requests what names the step's lists.
  void drafts(uint32_t dealt, uint32_t checked, uint32_t kept) {
    drafts_[0] += dealt;
    drafts_[1] += checked;
    drafts_[2] += kept;
    drafts_[3] = std::max(drafts_[3], checked);
  }

  // The rows of the verify a round's planner chose, pending ids and drafts, and whether they are a list of draft trees.
  void planned(uint32_t rows, bool trees) {
    planned_[0] += rows;
    planned_[1] += trees;
  }

  bool on() const { return on_; }
  RoundPart part() const { return part_; }
  double ms(RoundPart p) const { return ms_[size_t(p)]; }
  double total_ms() const { return std::chrono::duration<double, std::milli>(at_ - start_).count(); }
  // times the host waited for the cards in the draft call (0) and the verify call (1): two cards' lists submitted
  // together are one
  uint32_t waits(size_t call) const { return waits_[call]; }

  // --- the engine's side: these count only inside the step (a commit or a snapshot outside it stays in its caller's
  // part) ---
  bool in_call() const { return part_ >= RoundPart::DraftBuild && part_ <= RoundPart::VerifyRows; }
  bool in_step() const { return part_ >= RoundPart::DraftBuild && part_ <= RoundPart::Commit; }
  void submitting(Clock::time_point now = Clock::now()) {
    if (!in_call()) return;
    if (part_ != call(kWait)) ++waits_[part_ >= RoundPart::VerifyBuild];
    enter(call(kSubmit), now);
  }
  // `now` on both sides of the wait: the cards run from the submission on
  void waiting(Clock::time_point now = Clock::now()) {
    if (in_call()) enter(call(kWait), now);
  }
  // the verify's lists are submitted, the rows they read are still coming in: until the next wait for a fence
  void rows(Clock::time_point now = Clock::now()) {
    if (in_call() && part_ >= RoundPart::VerifyBuild) enter(RoundPart::VerifyRows, now);
  }
  void waited(Clock::time_point now = Clock::now()) {
    if (in_call()) enter(call(kRead), now);
  }

 private:
  static constexpr uint8_t kSubmit = 1, kWait = 2, kRead = 3;
  RoundPart call(uint8_t step) const {   // that step of the draft or the verify call under way
    const RoundPart first = part_ >= RoundPart::VerifyBuild ? RoundPart::VerifyBuild : RoundPart::DraftBuild;
    return RoundPart(uint8_t(first) + step);
  }
  void clear(Clock::time_point now) {
    ms_ = {};
    waits_ = {};
    drafts_ = {};
    planned_ = {};
    part_ = RoundPart::Rest;
    start_ = at_ = now;
  }

  std::array<double, kRoundParts> ms_{};
  std::array<uint32_t, 2> waits_{};
  std::array<uint32_t, 4> drafts_{};
  std::array<uint32_t, 2> planned_{};
  Clock::time_point start_{}, at_{};
  RoundPart part_ = RoundPart::Rest;
  bool on_ = false;
};

// The round the calling thread is timed in (null: none).
inline constinit thread_local RoundParts* round_parts = nullptr;

// The calling thread timed in `r` for a scope (null: in none).
class RoundTimed {
 public:
  explicit RoundTimed(RoundParts* r) : was_(round_parts) { round_parts = r; }
  ~RoundTimed() { round_parts = was_; }
  RoundTimed(const RoundTimed&) = delete("restores the thread's round at its scope's end");
  RoundTimed& operator=(const RoundTimed&) = delete("restores the thread's round at its scope's end");

 private:
  RoundParts* was_;
};

inline void round_part(RoundPart p) {
  if (round_parts) round_parts->enter(p);
}
// A verify call (or a plain step) begins.
inline void round_verify() {
  if (round_parts && round_parts->in_step()) round_parts->enter(RoundPart::VerifyBuild);
}
// The submitted verify's n-gram rows are waited for.
inline void round_rows() {
  if (round_parts) round_parts->rows();
}
// The verify's rows are read; the drafts are compared with them.
inline void round_accept() {
  if (round_parts && round_parts->in_call()) round_parts->enter(RoundPart::Accept);
}

// `record` records a command list a round needs and does not have: on the step log which requests it is for, why it is
// recorded and how long that took.
template <class F>
void round_records(std::string_view why, std::span<const uint32_t> requests, F&& record) {
  const auto t0 = RoundParts::Clock::now();
  record();
  if (!round_parts) return;
  std::string of;
  for (uint32_t q : requests) of += std::format(" {:d}", q);
  std::print(stderr, "step log: {:.3f} list of requests{} recorded in {:.2f} ms: {}\n",
             std::chrono::duration<double>(t0.time_since_epoch()).count(), of,
             std::chrono::duration<double, std::milli>(RoundParts::Clock::now() - t0).count(), why);
}

// A deferred commit made inside the step: its scope is the commit part, then the part it interrupted goes on.
class RoundCommit {
 public:
  RoundCommit() : on_(round_parts && round_parts->in_step()) {
    if (!on_) return;
    was_ = round_parts->part();
    round_parts->enter(RoundPart::Commit);
  }
  ~RoundCommit() {
    if (on_) round_parts->enter(was_);
  }
  RoundCommit(const RoundCommit&) = delete("ends its part at its scope's end");
  RoundCommit& operator=(const RoundCommit&) = delete("ends its part at its scope's end");

 private:
  bool on_;
  RoundPart was_ = RoundPart::Rest;
};

}  // namespace common
