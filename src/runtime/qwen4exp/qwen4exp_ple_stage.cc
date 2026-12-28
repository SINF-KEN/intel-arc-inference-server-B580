#include "runtime/qwen4exp/qwen4exp_ple_stage.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "loader/qwen4exp_ple_hash.h"

namespace runtime::qwen4exp {

Q4PleStage::Q4PleStage(l0::Context& ctx, loader::Q4PleReader& rd, const model::Qwen4ExpDesc& d, uint32_t rows)
    : Q4PleStage(nullptr, rd, d, rows) {
  l0::Mem m(ctx, l0::MemKind::Host, size_t(rows) * row_bytes(d));
  mem_.swap(m);
  at_ = static_cast<uint8_t*>(mem_.ptr());
  std::memset(at_, 0, mem_.size());
}

Q4PleStage::Q4PleStage(uint8_t* at, loader::Q4PleReader& rd, const model::Qwen4ExpDesc& d, uint32_t rows)
    : at_(at),
      rd_(rd),
      rows_(rows),
      eos_(d.ple_eos),
      dim_(d.ple_dim),
      mult_(loader::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed)),
      sizes_(loader::q4_ple_primes(d.ple_base, d.ple_heads, 0)),
      offsets_(loader::q4_ple_offsets(sizes_)),
      ahead_(rows),
      last_(size_t(rows) * kHeads, 0) {
  if (d.ple_heads != kHeads || rd.heads() != kHeads || rd.dim() != dim_)
    throw std::invalid_argument("runtime::qwen4exp::Q4PleStage: the n-gram table is not 16 heads of the descriptor's " +
                                std::to_string(dim_));
}

Q4PleStage::~Q4PleStage() {
  try {
    finish();
    drain();
  } catch (...) {
  }
}

template <class At>
std::array<uint64_t, Q4PleStage::kHeads> Q4PleStage::ids_at(uint32_t p, uint32_t t0, At at) const {
  const uint32_t t1 = p >= 1 ? at(p - 1) : eos_;
  const uint32_t t2 = t1 != eos_ && p >= 2 ? at(p - 2) : eos_;
  return loader::q4_ple_ids(t0, t1, t2, mult_, sizes_, offsets_);
}

void Q4PleStage::retire(Ahead& a) {
  if (!std::exchange(a.live, false)) return;
  try {
    rd_.collect(a.ticket);
  } catch (...) {   // no list takes this row
  }
}

void Q4PleStage::drain() {
  for (Ahead& a : ahead_) retire(a);
  end_late();
}

void Q4PleStage::end_late() {
  for (uint64_t t : std::exchange(late_, {})) try {
      rd_.collect(t);
    } catch (...) {   // its step has failed already
    }
}

void Q4PleStage::ahead(uint32_t pos, const uint32_t* toks, uint32_t m, uint32_t n) {
  if (m >= rows_) return;
  end_late();
  n = std::min(n, rows_ - m);
  for (uint32_t r = m; r < m + n; ++r) retire(ahead_[r]);   // an earlier read into a row ends before it is read again
  std::vector<uint64_t> ids(size_t(n) * kHeads);
  for (uint32_t r = m; r < m + n; ++r) {
    ahead_[r].ids = ids_at(pos + r, toks[r], [&](uint32_t q) { return q >= pos ? toks[q - pos] : ring_[q % kRing]; });
    std::memcpy(&ids[size_t(r - m) * kHeads], ahead_[r].ids.data(), sizeof(ahead_[r].ids));
  }
  const loader::Q4PleReader::Together together(&rd_);   // a ticket a row, one wake
  for (uint32_t r = m; r < m + n; ++r) {
    ahead_[r].ticket = rd_.issue(&ids[size_t(r - m) * kHeads], 1, at_ + size_t(r) * kHeads * dim_);
    ahead_[r].live = true;
  }
}

void Q4PleStage::begin(uint32_t pos, const uint32_t* toks, uint32_t n) {
  if (n > rows_)
    throw std::out_of_range("runtime::qwen4exp::Q4PleStage: a list of " + std::to_string(n) + " rows over " +
                            std::to_string(rows_) + " staging rows");
  end_late();
  std::vector<uint64_t> miss;
  miss_rows_.clear();
  wait_.clear();
  for (uint32_t m = 0; m < n; ++m) {
    const std::array<uint64_t, kHeads> ids =
        ids_at(pos + m, toks[m], [&](uint32_t q) { return q >= pos ? toks[q - pos] : ring_[q % kRing]; });
    std::memcpy(&last_[size_t(m) * kHeads], ids.data(), sizeof(ids));
    Ahead& a = ahead_[m];
    if (a.live) {
      if (a.ids == ids) {   // read ahead for this very row: finish() waits for it
        a.live = false;
        wait_.push_back(a.ticket);
        continue;
      }
      retire(a);   // another row's read into this one: done before the row is read again
    }
    miss.insert(miss.end(), ids.begin(), ids.end());
    miss_rows_.push_back(m);
  }
  // a row past n (a draft cut after it was read ahead) is in no list: its read ends before the row is read into again
  miss_ticket_ = 0;
  if (!miss.empty()) {   // the rows not read ahead: one ticket, each row's 16 into its place
    bool contiguous = true;
    for (size_t i = 0; i < miss_rows_.size(); ++i) contiguous = contiguous && miss_rows_[i] == miss_rows_[0] + i;
    if (contiguous) {
      miss_ticket_ = rd_.issue(miss.data(), miss_rows_.size(),
                               at_ + size_t(miss_rows_[0]) * kHeads * dim_);
      miss_rows_.clear();
    } else {
      tmp_.resize(miss_rows_.size() * kHeads * dim_);
      miss_ticket_ = rd_.issue(miss.data(), miss_rows_.size(), tmp_.data());
    }
  }
  for (uint32_t m = 0; m < n; ++m) ring_[(pos + m) % kRing] = toks[m];
}

void Q4PleStage::finish(Clock::time_point until) {
  std::exception_ptr err;
  const auto landed = [&](uint64_t t) {
    try {
      if (!rd_.ended(t, until)) {
        late_.push_back(t);
        throw std::runtime_error("the n-gram table: a step's rows did not come from the drive within " +
                                 std::to_string(kLimit.count()) + " s: it is slow or busy");
      }
      rd_.collect(t);
      return true;
    } catch (...) {
      if (!err) err = std::current_exception();
      return false;
    }
  };
  for (uint64_t t : std::exchange(wait_, {})) landed(t);
  if (const uint64_t t = std::exchange(miss_ticket_, 0); t != 0 && landed(t))
    for (size_t i = 0; i < miss_rows_.size(); ++i)
      std::memcpy(at_ + size_t(miss_rows_[i]) * kHeads * dim_, tmp_.data() + i * kHeads * dim_, kHeads * dim_);
  if (err) std::rethrow_exception(err);
}

std::vector<uint64_t> Q4PleStage::prompt_ids(uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C) const {
  std::vector<uint64_t> all(size_t(C) * kHeads);
  const auto at = [&](uint32_t q) { return q >= base ? ids[q - base] : ring_[q % kRing]; };
  for (uint32_t m = 0; m < C; ++m) {
    const std::array<uint64_t, kHeads> r = ids_at(pos + m, ids[pos - base + m], at);
    std::memcpy(&all[size_t(m) * kHeads], r.data(), sizeof(r));
  }
  return all;
}

uint64_t Q4PleStage::chunk(uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C, uint8_t* dst) {
  return rd_.issue(prompt_ids(base, ids, pos, C).data(), C, dst);
}

void Q4PleStage::warm(uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C) {
  rd_.warm(prompt_ids(base, ids, pos, C).data(), C);
}

void Q4PleStage::note(uint32_t base, const uint32_t* ids, uint32_t n) {
  for (uint32_t i = n > kRing ? n - kRing : 0; i < n; ++i) ring_[(base + i) % kRing] = ids[i];
}

void Q4PleStage::set_ring(const uint32_t* ring) { std::memcpy(ring_.data(), ring, sizeof(ring_)); }

Q4PleChunks::~Q4PleChunks() {
  {
    const std::lock_guard l(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (look_up_.joinable()) look_up_.join();
  if (land_.joinable()) land_.join();
}

size_t Q4PleChunks::start(Q4PleStage& stage, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C, uint8_t* dst,
                          l0::SyncEventPool& ev, uint32_t at) {
  ev.host_reset(at);
  return start(stage, base, ids, pos, C, dst, [&ev, at] { ev.host_signal(at); });
}

size_t Q4PleChunks::start(Q4PleStage& stage, uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C, uint8_t* dst,
                          std::function<void()> signal) {
  size_t k;
  {
    const std::lock_guard l(mu_);
    k = jobs_.size();
    jobs_.push_back({&stage, base, ids, pos, C, dst, std::move(signal)});
  }
  if (!look_up_.joinable()) {
    look_up_ = std::thread([this] { look_up(); });
    land_ = std::thread([this] { land(); });
  }
  cv_.notify_all();
  return k;
}

void Q4PleChunks::hand(size_t k) {
  std::unique_lock l(mu_);
  Job& j = jobs_.at(k);
  if (j.stage->reader().expected_s(size_t(j.C) * Q4PleStage::kHeads) > kSlowS)
    cv_.wait(l, [&] { return j.landed; });
  else if (!j.handed)
    j.handed = Clock::now();
}

void Q4PleChunks::wait(size_t k) {
  std::unique_lock l(mu_);
  Job& j = jobs_.at(k);
  cv_.wait(l, [&] { return j.landed; });
  if (j.err) std::rethrow_exception(j.err);
}

void Q4PleChunks::look_up() {
  for (size_t k = 0;; ++k) {
    std::unique_lock l(mu_);
    cv_.wait(l, [&] { return stop_ || k < jobs_.size(); });
    if (k >= jobs_.size()) return;
    Job& j = jobs_[k];
    l.unlock();
    try {
      j.ticket = j.stage->chunk(j.base, j.ids, j.pos, j.C, j.dst);
    } catch (...) {
      j.err = std::current_exception();
    }
    l.lock();
    j.issued = Clock::now();
    j.looked_up = true;
    cv_.notify_all();
  }
}

void Q4PleChunks::land() {
  std::vector<std::pair<loader::Q4PleReader*, uint64_t>> late;   // given up on: they end before the slots are used again
  Clock::time_point before{};                                    // the chunk before landed
  for (size_t k = 0;; ++k) {
    std::unique_lock l(mu_);
    cv_.wait(l, [&] { return k < jobs_.size() ? jobs_[k].looked_up : stop_; });
    if (k >= jobs_.size()) break;
    Job& j = jobs_[k];
    l.unlock();
    std::exception_ptr err = j.err;
    if (!err) try {
        loader::Q4PleReader& rd = j.stage->reader();
        const size_t reads = rd.reads(j.ticket);
        bool given_up = false;
        while (!given_up && !rd.ended(j.ticket, Clock::now() + std::chrono::milliseconds(50))) {
          const std::lock_guard g(mu_);   // hand() may come while the reads run
          given_up = j.handed && Clock::now() > *j.handed + Q4PleStage::kLimit;
        }
        const Clock::time_point now = Clock::now();
        rd.landed(reads, std::chrono::duration<double>(now - std::max(j.issued, before)).count());
        before = now;
        if (given_up) {
          late.emplace_back(&rd, j.ticket);
          throw std::runtime_error("the n-gram table: a prompt chunk's rows did not come from the drive within " +
                                   std::to_string(Q4PleStage::kLimit.count()) +
                                   " s: it is slow or busy");
        }
        rd.collect(j.ticket);
      } catch (...) {
        err = std::current_exception();
      }
    try {
      j.signal();
    } catch (...) {
      if (!err) err = std::current_exception();
    }
    l.lock();
    j.err = err;
    j.landed = true;
    cv_.notify_all();
  }
  for (const auto& [rd, t] : late) try {
      rd->collect(t);
    } catch (...) {   // its prompt has failed already
    }
}

}  // namespace runtime::qwen4exp
