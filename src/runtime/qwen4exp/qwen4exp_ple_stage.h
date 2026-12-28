#pragma once
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "loader/qwen4exp_ple_reader.h"
#include "model/qwen4exp.h"

// --n-gram-location ssd: one request's PLE q rows read from the drive (loader::Q4PleReader) into the staging rows the staged
// gather reads (q4_ple.cl -DPLE_STAGED; Qwen4ExpBuffers::ple_stage), and the host's copy of the id history that names
// them. The card still computes every id itself (its ring, ids_out); the host computes the same ids by the kernel's
// rule (loader::q4_ple_ids; t1 = id(p - 1), EOS before position 0; t2 = id(p - 2) unless t1 is EOS) from the tokens it
// submits and this history - the gather's ring writes mirrored: every row a list carries at pos + m writes slot
// (pos + m) % 16 here as the decode gather does there. A rejected verify row leaves a stale slot on both sides; the
// next list rewrites it before any row reads it. Qwen4ExpEngine and Qwen4ExpTpEngine use it alike.
namespace runtime::qwen4exp {

class Q4PleStage {
 public:
  static constexpr uint32_t kHeads = 16, kRing = 16;
  // The staging rows [rows][16][dim] in host memory on `ctx` (every card of the context reads them); dim the
  // descriptor's PLE head width (160 on Flash-Next).
  static size_t row_bytes(const model::Qwen4ExpDesc& d) { return size_t(kHeads) * d.ple_dim; }
  Q4PleStage(l0::Context& ctx, loader::Q4PleReader& rd, const model::Qwen4ExpDesc& d, uint32_t rows);
  // ... in the caller's memory, `rows` rows of row_bytes(d)
  Q4PleStage(uint8_t* at, loader::Q4PleReader& rd, const model::Qwen4ExpDesc& d, uint32_t rows);
  ~Q4PleStage();
  Q4PleStage(const Q4PleStage&) = delete("owns card memory and Level Zero objects; pass it by reference");
  Q4PleStage& operator=(const Q4PleStage&) = delete("owns card memory and Level Zero objects; pass it by reference");
  void* rows() const { return at_; }

  // Rows m .. m + n - 1 of the next list (position pos + r) will carry toks[r]; toks[0 .. m + n - 1] are known: their
  // reads start now, a ticket each, so the draft steps (or whatever runs before that list) hide them.
  void ahead(uint32_t pos, const uint32_t* toks, uint32_t m, uint32_t n = 1);
  // Right before a list of n rows at pos (row m: toks[m]): every row's 16 q rows in the staging (an ahead() read whose
  // ids still match is waited for, the rest read now); the history takes the rows. Throws the reader's I/O error.
  void stage(uint32_t pos, const uint32_t* toks, uint32_t n) {
    begin(pos, toks, n);
    finish();
  }
  // stage() in two halves around the list's submit: begin computes the ids and starts the reads still missing (it waits
  // only for a read ahead whose ids no longer match), finish waits for every read of the step's n rows - the list waits
  // on an event the caller signals after it (Qwen4ExpBuffers::ple_ready).
  void begin(uint32_t pos, const uint32_t* toks, uint32_t n);
  // finish waits until `until` at most, kLimit after the submit: the driver takes a card whose work waits for 5 s for
  // hung and resets it. The rows still out then fail the step like a read's error: the caller signals the event, the
  // list runs over what the staging holds, its result is dropped and the engine's state_lost() says so, so the request is
  // computed again. Their reads end before the staging is used again.
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::seconds kLimit{2};
  void finish(Clock::time_point until = Clock::now() + kLimit);
  // A prompt chunk: positions [pos, pos + C) of the prompt `ids` (ids[0] at position `base`) into `dst`
  // ([C][16][160]); returns the reader's ticket. A row the reader's cache holds is copied here, on the calling thread
  // (about 90 ns a row, 16 rows a position): a prompt's chunks go through Q4PleChunks instead. Reads the history only.
  uint64_t chunk(uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C, uint8_t* dst);
  void collect(uint64_t ticket) { rd_.collect(ticket); }
  // The rows of [pos, pos + C) into the reader's cache alone, for a later chunk() (`base`, `ids`: as there).
  void warm(uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C);
  // After a prompt of n ids from `base`: the history takes them. load_state / reset: the device's ring as it now holds
  // it (u32 [16]).
  void note(uint32_t base, const uint32_t* ids, uint32_t n);
  void set_ring(const uint32_t* ring);
  // The last stage()'s ids of row m (u64 [16]) - the check against the card's ids_out.
  const uint64_t* staged_ids(uint32_t m) const { return &last_[size_t(m) * kHeads]; }
  loader::Q4PleReader& reader() const { return rd_; }

 private:
  struct Ahead {
    bool live = false;
    std::array<uint64_t, kHeads> ids{};
    uint64_t ticket = 0;
  };
  // the 16 ids of position p with token t0, its predecessors read by `at` (the kernel's EOS rule)
  // the row ids of a prompt's positions [pos, pos + C) (chunk's arguments)
  std::vector<uint64_t> prompt_ids(uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C) const;
  template <class At>
  std::array<uint64_t, kHeads> ids_at(uint32_t p, uint32_t t0, At at) const;
  void drain();             // every ahead() read ended, and the late ones
  void end_late();          // the reads a finish() gave up on, ended
  void retire(Ahead& a);    // a read ahead that no list takes, ended (its error is nobody's)

  l0::Mem mem_;   // empty over the caller's memory
  uint8_t* at_;
  loader::Q4PleReader& rd_;
  uint32_t rows_, eos_, dim_;
  std::array<uint64_t, 3> mult_;
  std::vector<uint64_t> sizes_, offsets_;
  std::array<uint32_t, kRing> ring_{};
  std::vector<Ahead> ahead_;
  std::vector<uint64_t> last_;
  // begin's reads finish() waits for: the matching reads ahead, the rest's ticket (into tmp_ when not contiguous)
  std::vector<uint64_t> wait_;
  std::vector<uint64_t> late_;   // the reads a finish() gave up on: they may still write the staging and tmp_
  std::vector<uint32_t> miss_rows_;
  std::vector<uint8_t> tmp_;
  uint64_t miss_ticket_ = 0;
};

// A prompt's chunks' PLE rows on two threads of their own, so the cards start on the prompt while its rows are looked up
// and read: one looks the chunks up in the order they were started (Q4PleStage::chunk), the other waits for each one's
// reads in that order and signals its event, which the chunk's gather waits for on the device (Q4PleRows::ready). The
// event is signalled when a read failed too, so no list waits forever: the chunk then runs over what its slot holds, and
// wait() throws the read's error. Where the drive would take longer than kSlowS for a chunk (Q4PleReader::expected_s)
// the host waits, before the chunk's lists are submitted (hand()), and no card does. Lives inside one prefill call; the
// destructor waits for everything started.
class Q4PleChunks {
 public:
  Q4PleChunks() = default;
  ~Q4PleChunks();
  Q4PleChunks(const Q4PleChunks&) = delete("runs its own threads; pass it by reference");
  Q4PleChunks& operator=(const Q4PleChunks&) = delete("runs its own threads; pass it by reference");
  // Q4PleStage::chunk's arguments (`ids` outlives this object), then the event: number `at` of `ev`, reset here - no
  // list still waits for it. Returns the chunk's number for wait().
  size_t start(Q4PleStage& stage, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C, uint8_t* dst,
               l0::SyncEventPool& ev, uint32_t at);
  // ... `signal` called where the event would be signalled.
  size_t start(Q4PleStage& stage, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C, uint8_t* dst,
               std::function<void()> signal);
  // Right before chunk `k`'s first list is submitted. From then the chunk's rows have Q4PleStage::kLimit to land: past it
  // the event is signalled and wait() throws, as for a failed read. On a slow drive it returns once they have landed.
  void hand(size_t k);
  // Until chunk `k`'s event is signalled; throws the error its reads ended with.
  void wait(size_t k);

 private:
  static constexpr double kSlowS = 1.0;
  using Clock = Q4PleStage::Clock;
  struct Job {
    Q4PleStage* stage;
    uint32_t base;
    const uint32_t* ids;
    uint32_t pos, C;
    uint8_t* dst;
    std::function<void()> signal;
    uint64_t ticket = 0;
    Clock::time_point issued{};
    std::optional<Clock::time_point> handed{};
    bool looked_up = false, landed = false;
    std::exception_ptr err{};
  };
  void look_up();
  void land();
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> jobs_;   // a job stays where it is while others are added
  bool stop_ = false;
  std::thread look_up_, land_;
};

}  // namespace runtime::qwen4exp
