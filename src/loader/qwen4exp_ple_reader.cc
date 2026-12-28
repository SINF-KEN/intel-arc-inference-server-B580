#include "loader/qwen4exp_ple_reader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>

namespace loader {

// A ticket's reads in one array the pool takes from in order (next, under the queue's lock) - no allocation a read.
struct Q4PleReader::Ticket {
  std::vector<Job> jobs;
  std::vector<Target> to;
  size_t next = 0;
  std::atomic<size_t> left{0};
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  std::exception_ptr err;
};

bool q4_ple_rotational(const std::string& path, std::string* dev) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return false;
  const std::string blk = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
  std::error_code ec;
  const std::filesystem::path real = std::filesystem::canonical(blk, ec);
  if (dev) *dev = ec ? blk : real.filename().string();
  for (const std::string& q : {blk + "/queue/rotational", blk + "/../queue/rotational"}) {   // a disk, a partition
    std::ifstream f(q);
    int r = 0;
    if (f >> r) return r != 0;
  }
  return false;
}

std::unique_ptr<Q4PleReader> q4_ple_open_reader(const Q4PleHost& h, std::string* line) {
  std::string dev;
  if (q4_ple_rotational(h.q_path(0), &dev))
    throw std::runtime_error("the n-gram table (" + h.dir + ") is on a rotational disk (" + dev + "); --n-gram-location ssd reads "
                             "it at random: copy the model to an SSD, or use --n-gram-location ram");
  auto rd = std::make_unique<Q4PleReader>(h);
  std::vector<uint64_t> ids;
  uint64_t x = 0x9E3779B97F4A7C15ull;
  constexpr uint32_t kProbe = 512;   // 8,192 rows: enough reads for the drive's pace
  for (uint32_t p = 0; p < kProbe; ++p)
    for (uint32_t i = 0; i < h.heads(); ++i) {
      x = q4_splitmix64(x);
      ids.push_back(h.offsets[i] + x % h.rows(i));
    }
  std::vector<uint8_t> dst(ids.size() * h.dim());
  const auto t0 = std::chrono::steady_clock::now();
  rd->collect(rd->issue(ids.data(), kProbe, dst.data()));
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  rd->landed(ids.size(), s);
  rd->reset_counters();
  if (line)
    *line = std::format("n-gram table: on the drive ({}, {}): its q rows read on demand by {} threads, a row cache of {} rows "
                        "({:.0f} MB); probe {} rows in {:.1f} ms = {:.0f} rows/s; the scales pinned",
                        h.dir, dev, rd->threads(), rd->cache_rows(), double(rd->cache_rows()) * h.dim() / 1e6, ids.size(),
                        s * 1e3, double(ids.size()) / s);
  return rd;
}

Q4PleReader::Q4PleReader(const Q4PleHost& h, unsigned threads, size_t cache_rows)
    : dim_(h.dim()), offsets_(h.offsets), sets_(std::max<size_t>(1, cache_rows / kWays)), lat_(kLatBuckets) {
  if (h.offsets.size() != h.heads())
    throw std::runtime_error("n-gram table file " + h.dir + ": " + std::to_string(h.offsets.size()) + " head offsets for " +
                             std::to_string(h.heads()) + " heads");
  for (uint32_t i = 0; i < h.heads(); ++i) {
    path_.push_back(h.q_path(i));
    qoff_.push_back(h.q_offset(i));
    rows_.push_back(h.rows(i));
    const int fd = ::open(path_.back().c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0)
      throw std::runtime_error("the n-gram table's shard " + path_.back() + " cannot be opened for direct reads (" +
                               std::strerror(errno) + ") - --n-gram-location ssd reads it with O_DIRECT; use --n-gram-location ram");
    fd_.push_back(fd);
    struct stat st {};
    if (::fstat(fd, &st) != 0 || uint64_t(st.st_size) < qoff_.back() + rows_.back() * dim_)
      throw std::runtime_error("the n-gram table's shard " + path_.back() + " is " + std::to_string(st.st_size) +
                               " B, shorter than its header's 'ple.h" + std::to_string(i) + ".q' (ends at byte " +
                               std::to_string(qoff_.back() + rows_.back() * dim_) + ") - download it again");
  }
  tag_.assign(sets_ * kWays, 0);
  age_.assign(sets_ * kWays, 0);
  data_.resize(sets_ * kWays * dim_);
  for (unsigned i = 0; i < std::max(1u, threads); ++i) pool_.emplace_back([this] { run(); });
}

Q4PleReader::~Q4PleReader() {
  {
    const std::lock_guard l(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (std::thread& t : pool_) t.join();
  for (int fd : fd_) ::close(fd);
}

bool Q4PleReader::cache_get(uint64_t id, uint8_t* dst) {
  const size_t set = size_t((id * 0x9E3779B97F4A7C15ull) >> 20) % sets_;
  const std::lock_guard l(set_mu_[set % set_mu_.size()]);
  for (uint32_t w = 0; w < kWays; ++w)
    if (tag_[set * kWays + w] == id + 1) {
      age_[set * kWays + w] = ++clock_;
      if (dst) std::memcpy(dst, &data_[(set * kWays + w) * dim_], dim_);
      return true;
    }
  return false;
}

void Q4PleReader::cache_put(uint64_t id, const uint8_t* src) {
  const size_t set = size_t((id * 0x9E3779B97F4A7C15ull) >> 20) % sets_;
  const std::lock_guard l(set_mu_[set % set_mu_.size()]);
  uint32_t v = 0;
  for (uint32_t w = 0; w < kWays; ++w) {
    if (tag_[set * kWays + w] == id + 1) return;   // another ticket's read put it there first
    if (age_[set * kWays + w] < age_[set * kWays + v]) v = w;
  }
  tag_[set * kWays + v] = id + 1;
  age_[set * kWays + v] = ++clock_;
  std::memcpy(&data_[(set * kWays + v) * dim_], src, dim_);
}

uint64_t Q4PleReader::issue(const uint64_t* ids, size_t n, uint8_t* dst) {
  const uint32_t H = heads();
  auto t = std::make_shared<Ticket>();
  // the missed rows, each with its read's key (head, page, two pages); the rows of one key share its read. Keys into
  // job indices by a flat table (linear probing, at least twice the rows): a 4,096-position chunk has
  // 65,536 rows, too many for a map and a vector a read.
  struct Miss {
    uint64_t key;
    uint32_t j, at;
  };
  std::vector<Miss> miss;
  miss.reserve(n * H);
  uint64_t hits = 0;
  for (size_t j = 0; j < n * H; ++j) {
    const uint32_t h = uint32_t(j % H);
    const uint64_t id = ids[j];
    if (id < offsets_[h] || id - offsets_[h] >= rows_[h])
      throw std::out_of_range("Q4PleReader::issue: row id " + std::to_string(id) + " is outside head " +
                              std::to_string(h) + "'s rows [" + std::to_string(offsets_[h]) + ", " +
                              std::to_string(offsets_[h] + rows_[h]) + ")");
    if (cache_get(id, dst ? dst + j * dim_ : nullptr)) {
      ++hits;
      continue;
    }
    const uint64_t at = qoff_[h] + (id - offsets_[h]) * dim_;
    const uint64_t page = at / kPage;
    const bool two = (at + dim_ - 1) / kPage != page;
    miss.push_back({(uint64_t(h) << 56) | (page << 1) | (two ? 1 : 0), uint32_t(j), uint32_t(at - page * kPage)});
  }
  size_t cap = 16;
  while (cap < 2 * miss.size()) cap <<= 1;
  std::vector<uint64_t> slot_key(cap);   // key + 1, 0 = empty
  std::vector<uint32_t> slot_job(cap);
  std::vector<uint32_t> job_of(miss.size());
  for (size_t i = 0; i < miss.size(); ++i) {
    const uint64_t k = miss[i].key;
    size_t s = size_t((k * 0x9E3779B97F4A7C15ull) >> 32) & (cap - 1);
    while (slot_key[s] != 0 && slot_key[s] != k + 1) s = (s + 1) & (cap - 1);
    if (slot_key[s] == 0) {
      slot_key[s] = k + 1;
      slot_job[s] = uint32_t(t->jobs.size());
      const uint32_t h = uint32_t(k >> 56);
      const uint64_t page = (k & ((uint64_t(1) << 56) - 1)) >> 1;
      t->jobs.push_back({h, uint32_t((k & 1) ? 2 * kPage : kPage), page * kPage, 0, 0});
    }
    job_of[i] = slot_job[s];
    ++t->jobs[job_of[i]].tn;
  }
  uint32_t t0 = 0;
  for (Job& jb : t->jobs) {
    jb.t0 = t0;
    t0 += jb.tn;
    jb.tn = 0;
  }
  t->to.resize(miss.size());
  for (size_t i = 0; i < miss.size(); ++i) {
    Job& jb = t->jobs[job_of[i]];
    t->to[jb.t0 + jb.tn++] = {dst ? dst + size_t(miss[i].j) * dim_ : nullptr, miss[i].at, ids[miss[i].j]};
  }
  rows_n_ += n * H;
  hits_ += hits;
  const size_t jobs = t->jobs.size();
  t->left = jobs;
  uint64_t ticket;
  {
    const std::lock_guard l(mu_);
    ticket = next_ticket_++;
    if (dst) live_[ticket] = t;
    if (jobs == 0) {
      t->done = true;
      return ticket;
    }
    q_.push_back(t);
  }
  if (together_ == 0) {
    wake(jobs);
  } else {
    unwoken_ += jobs;
    if (together_ == 0) wake_first(unwoken_.exchange(0));   // the scope ended in between, on another thread
  }
  return ticket;
}

// Outside the lock (a woken thread takes mu_ at once). A prompt chunk's reads wake the pool; a decode step's wake at
// most kWakeFirst threads and every thread that takes a read while more wait wakes one more (run): the issuing thread
// waits on the 8-row verify's submit (Qwen4-35B-A3B, the 7 draft rows' ~56 reads: a wake call each, under the lock,
// took it 147 us; one ticket and 8 wakes 22 us).
void Q4PleReader::wake(size_t jobs) {
  if (jobs >= pool_.size()) {
    cv_.notify_all();
  } else {
    wake_first(jobs);
  }
}

void Q4PleReader::wake_first(size_t jobs) {
  for (size_t i = 0; i < std::min(jobs, kWakeFirst); ++i) cv_.notify_one();
}

void Q4PleReader::collect(uint64_t ticket) {
  std::shared_ptr<Ticket> t;
  {
    const std::lock_guard l(mu_);
    const auto it = live_.find(ticket);
    if (it == live_.end()) throw std::logic_error("Q4PleReader::collect: ticket " + std::to_string(ticket) + " is not live");
    t = it->second;
    live_.erase(it);
  }
  if (const size_t n = unwoken_.exchange(0)) wake_first(n);   // inside a Together scope: its reads may be this ticket's
  const auto t0 = std::chrono::steady_clock::now();
  std::unique_lock l(t->mu);
  t->cv.wait(l, [&] { return t->done; });
  wait_ns_ += uint64_t(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count());
  if (t->err) std::rethrow_exception(t->err);
}

bool Q4PleReader::ended(uint64_t ticket, std::chrono::steady_clock::time_point until) {
  std::shared_ptr<Ticket> t;
  {
    const std::lock_guard l(mu_);
    const auto it = live_.find(ticket);
    if (it == live_.end()) throw std::logic_error("Q4PleReader::ended: ticket " + std::to_string(ticket) + " is not live");
    t = it->second;
  }
  if (const size_t n = unwoken_.exchange(0)) wake_first(n);   // as collect
  const auto t0 = std::chrono::steady_clock::now();
  std::unique_lock l(t->mu);
  const bool done = t->cv.wait_until(l, until, [&] { return t->done; });
  wait_ns_ += uint64_t(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count());
  return done;
}

void Q4PleReader::landed(size_t reads, double s) {
  for (double was = chunk_max_s_; s > was && !chunk_max_s_.compare_exchange_weak(was, s);) {}
  if (reads >= kPaceReads) read_s_ = s / double(reads);
}

size_t Q4PleReader::reads(uint64_t ticket) {
  const std::lock_guard l(mu_);
  return live_.at(ticket)->jobs.size();
}

void Q4PleReader::run() {
  const std::unique_ptr<uint8_t, decltype(&std::free)> buf(static_cast<uint8_t*>(std::aligned_alloc(kPage, 2 * kPage)),
                                                           &std::free);
  for (;;) {
    std::shared_ptr<Ticket> t;
    size_t i = 0;
    bool more = false;
    {
      std::unique_lock l(mu_);
      cv_.wait(l, [&] { return stop_ || !q_.empty(); });
      if (q_.empty()) return;
      t = q_.front();
      i = t->next++;
      if (t->next == t->jobs.size()) q_.pop_front();
      more = !q_.empty();
    }
    if (more) cv_.notify_one();   // the next read's thread (issue wakes only the first few)
    read(*t, t->jobs[i], buf.get());
    if (--t->left == 0) {
      const std::lock_guard l(t->mu);
      t->done = true;
      t->cv.notify_all();
    }
  }
}

void Q4PleReader::read(Ticket& t, const Job& j, uint8_t* buf) {
  if (const unsigned d = delay_us_) std::this_thread::sleep_for(std::chrono::microseconds(d));
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t got = 0;
  int err = 0;
  while (got < j.len) {
    const ssize_t r = ::pread(fd_[j.head], buf + got, j.len - got, off_t(j.off + got));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) {
      err = r < 0 ? errno : 0;
      break;
    }
    got += uint64_t(r);
  }
  const uint64_t us = uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  ++lat_[std::min<uint64_t>(us, kLatBuckets - 1)];
  ++reads_;
  bytes_ += j.len;
  const Target* to = t.to.data() + j.t0;
  uint32_t need = 0;
  for (uint32_t k = 0; k < j.tn; ++k) need = std::max(need, to[k].at + dim_);
  if (got < need) {
    const std::lock_guard l(t.mu);
    if (!t.err)
      t.err = std::make_exception_ptr(std::runtime_error(std::format(
          "the n-gram table: a read of {} B at byte {} of {} {} - the drive or the file failed; the request fails, the "
          "next one reads again",
          j.len, j.off, path_[j.head], err ? std::string("failed: ") + std::strerror(err) : std::string("came back short"))));
    return;
  }
  for (uint32_t k = 0; k < j.tn; ++k) {
    if (to[k].dst) std::memcpy(to[k].dst, buf + to[k].at, dim_);
    cache_put(to[k].id, buf + to[k].at);
  }
}

Q4PleReader::Counters Q4PleReader::counters() const {
  Counters c;
  c.rows = rows_n_;
  c.hits = hits_;
  c.reads = reads_;
  c.bytes = bytes_;
  c.collect_wait_s = double(wait_ns_) / 1e9;
  c.chunk_max_s = chunk_max_s_;
  uint64_t total = 0;
  for (const auto& b : lat_) total += b;
  const auto pct = [&](double f) {
    const uint64_t want = uint64_t(f * double(total));
    uint64_t at = 0;
    for (size_t i = 0; i < lat_.size(); ++i)
      if ((at += lat_[i]) > want) return double(i);
    return double(lat_.size() - 1);
  };
  if (total) {
    c.p50_us = pct(0.5);
    c.p99_us = pct(0.99);
    c.p999_us = pct(0.999);
  }
  return c;
}

void Q4PleReader::reset_counters() {
  rows_n_ = hits_ = reads_ = bytes_ = wait_ns_ = 0;
  chunk_max_s_ = 0;
  for (auto& b : lat_) b = 0;
}

std::string Q4PleReader::line() const {
  const Counters c = counters();
  return std::format("n-gram table reads: {} rows, {:.1f} % from the row cache, {} reads ({:.1f} MB), read p50 / p99 / "
                     "p99.9 {:.0f} / {:.0f} / {:.0f} us, waited {:.3f} s, the longest prompt chunk {:.1f} ms",
                     c.rows, c.rows ? 100.0 * double(c.hits) / double(c.rows) : 0.0, c.reads, double(c.bytes) / 1e6,
                     c.p50_us, c.p99_us, c.p999_us, c.collect_wait_s, c.chunk_max_s * 1e3);
}

}  // namespace loader
