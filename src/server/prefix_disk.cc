#include "server/prefix_disk.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <stdexcept>

namespace server {

namespace fs = std::filesystem;

namespace {
constexpr char kMagic[8] = {'B', '7', '0', 'P', 'F', 'X', 'D', '1'};
constexpr uint32_t kVersion = 2;
constexpr uint32_t kMaxIds = 1u << 24;            // a header claiming more is not ours
constexpr size_t kMaxQueuedBytes = size_t(2) << 30;   // the stores' steady flow (past_queue writes are not counted)
constexpr size_t kMaxTouches = 4096;
constexpr uint64_t kWriteHeadroom = uint64_t(64) << 20;   // free space a write leaves on the filesystem
constexpr auto kStaleTemporary = std::chrono::hours(1);

struct FileHeader {
  char magic[8];
  uint32_t version, kind;
  uint8_t ns[16];
  uint64_t root, id, parent_id;
  uint32_t begin, end, n_ids, flags;
  uint32_t ring_from, spare;
  uint64_t state_bytes, kv_bytes, payload_sum;
  uint64_t header_sum;                   // over everything above and the ids
};
static_assert(sizeof(FileHeader) % 8 == 0);

uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

bool pread_all(int fd, void* buf, size_t n, uint64_t at) {
  auto* p = static_cast<uint8_t*>(buf);
  while (n > 0) {
    const ssize_t got = ::pread(fd, p, n, off_t(at));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) return false;
    p += got;
    at += uint64_t(got);
    n -= size_t(got);
  }
  return true;
}

bool write_all(int fd, const void* buf, size_t n) {
  const auto* p = static_cast<const uint8_t*>(buf);
  while (n > 0) {
    const ssize_t put = ::write(fd, p, n);
    if (put < 0 && errno == EINTR) continue;
    if (put <= 0) return false;
    p += put;
    n -= size_t(put);
  }
  return true;
}

bool ends_with(const std::string& s, const char* tail) {
  const size_t n = std::strlen(tail);
  return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
}

bool is_namespace_name(const std::string& s) {
  return s.size() == 32 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// The namespaces' files under `root`: the ones a prune may delete.
struct Listed {
  fs::path path;
  uint64_t bytes;
  fs::file_time_type mtime;
  std::string ns, name;
};
std::vector<Listed> list_files(const std::string& root) {
  std::vector<Listed> out;
  std::error_code ec, stat_ec;
  for (fs::directory_iterator d(root, ec), end; !ec && d != end; d.increment(ec)) {
    const std::string ns = d->path().filename().string();
    if (!is_namespace_name(ns) || !d->is_directory(stat_ec)) continue;
    std::error_code in;
    for (fs::directory_iterator f(d->path(), in), fend; !in && f != fend; f.increment(in)) {
      const std::string name = f->path().filename().string();
      const bool kv = ends_with(name, ".kv"), tmp = ends_with(name, ".tmp");
      if ((!kv && !tmp) || !f->is_regular_file(stat_ec)) continue;
      const uint64_t bytes = f->file_size(stat_ec);
      const auto mtime = f->last_write_time(stat_ec);
      if (!stat_ec) out.push_back({f->path(), bytes, mtime, ns, name});
    }
  }
  return out;
}
}  // namespace

uint64_t disk_checksum(const void* p, size_t n, uint64_t seed) {
  constexpr uint64_t M = 0x9E3779B97F4A7C15ull;
  const auto* b = static_cast<const uint8_t*>(p);
  uint64_t h[4] = {seed ^ 0x243F6A8885A308D3ull, seed ^ 0x13198A2E03707344ull, seed ^ 0xA4093822299F31D0ull,
                   seed ^ 0x082EFA98EC4E6C89ull};
  const auto lanes = [&h](const uint64_t (&w)[4]) {
    for (int l = 0; l < 4; ++l) h[l] = std::rotl((h[l] ^ w[l]) * M, 29);
  };
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    uint64_t w[4];
    std::memcpy(w, b + i, 32);
    lanes(w);
  }
  if (i < n) {
    uint64_t w[4] = {};
    std::memcpy(w, b + i, n - i);
    lanes(w);
  }
  return mix(mix(h[0] ^ n) ^ mix(h[1] + 1)) ^ mix(mix(h[2] + 2) ^ mix(h[3] + 3));
}

std::string disk_file_name(const DiskMeta& m) {
  return std::format("{}-{:08x}-{:016x}.kv", m.is_block ? 'b' : 's', m.end, m.id);
}

uint64_t disk_chain(uint64_t parent_id, const uint32_t* ids, size_t n) {
  uint64_t h = mix(parent_id ^ 0x2545F4914F6CDD1Dull);
  for (size_t i = 0; i < n; ++i) h = mix(h ^ (uint64_t(ids[i]) << 17) ^ i);
  return mix(h ^ n);
}

std::string disk_dir_problem(const std::string& dir) {
  std::error_code ec;
  if (!fs::exists(dir, ec))
    return std::format("--prefix-cache-disk: {} does not exist; create it (mkdir -p {}) or name another directory", dir, dir);
  if (!fs::is_directory(dir, ec))
    return std::format("--prefix-cache-disk: {} is not a directory; name a directory", dir);
  const std::string probe = std::format("{}/.b70-probe-{:d}", dir, int(::getpid()));
  const int fd = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0)
    return std::format("--prefix-cache-disk: cannot write in {} ({}); name a directory this user can write to", dir,
                       std::strerror(errno));
  ::close(fd);
  ::unlink(probe.c_str());
  return {};
}

uint64_t disk_free_bytes(const std::string& dir) {
  struct statvfs v{};
  if (::statvfs(dir.c_str(), &v) != 0) return 0;
  return uint64_t(v.f_bavail) * v.f_frsize;
}

uint64_t disk_held_bytes(const std::string& dir) {
  uint64_t n = 0;
  for (const Listed& f : list_files(dir))
    if (ends_with(f.name, ".kv")) n += f.bytes;
  return n;
}

std::string disk_dir_lock(const std::string& dir) {
  const std::string path = dir + "/.lock";
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
  if (fd < 0)
    return std::format("--prefix-cache-disk: cannot open {} ({}); name a directory this user can write to", path,
                       std::strerror(errno));
  if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
    ::close(fd);
    return std::format("--prefix-cache-disk: another server uses {}; give each server a directory of its own", dir);
  }
  return "";   // fd stays open: the lock lasts as long as the process
}

uint64_t disk_build_hash(const std::string& kernel_dir) {
  std::vector<fs::path> parts;
  for (const auto& e : fs::directory_iterator(kernel_dir))
    if (e.path().extension() == ".bin") parts.push_back(e.path());
  std::ranges::sort(parts);
  parts.insert(parts.begin(), fs::read_symlink("/proc/self/exe"));
  uint64_t build = 0;
  std::vector<char> bytes;
  for (const auto& p : parts) {
    const std::string name = p.filename().string();
    bytes.resize(fs::file_size(p));
    std::ifstream(p, std::ios::binary).read(bytes.data(), std::streamsize(bytes.size()));
    build = disk_checksum(bytes.data(), bytes.size(), disk_checksum(name.data(), name.size(), build));
  }
  return build;
}

uint64_t disk_snapshot_hash(const std::string& snapshot) {
  std::vector<std::string> files;
  for (const auto& e : fs::directory_iterator(snapshot)) {
    struct stat st{};
    if (::stat(e.path().c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;   // follows the hub's blob links
    files.push_back(std::format("{} {:d} {:d}.{:09d}", e.path().filename().string(), st.st_size, st.st_mtim.tv_sec,
                                st.st_mtim.tv_nsec));
  }
  std::ranges::sort(files);
  uint64_t h = 0;
  for (const std::string& f : files) h = disk_checksum(f.data(), f.size(), h);
  return h;
}

std::string disk_flags_identity(const std::string& prefill_backend, const std::string& layers, bool deterministic) {
  std::string id;
  if (!prefill_backend.empty()) id += " prefill-backend " + prefill_backend;
  if (!layers.empty()) id += " layers " + layers;
  if (deterministic) id += " deterministic";
  return id;
}

uint64_t auto_disk_cap(uint64_t free_bytes, uint64_t held_bytes) {
  const uint64_t half = (free_bytes + held_bytes) / 2;
  return half < (uint64_t(1) << 30) ? 0 : std::min(half, kAutoDiskCapMax);
}

PrefixDisk::PrefixDisk(const DiskConfig& cfg, const DiskIdentity& id) : cfg_(cfg), id_(id), cap_(cfg.cap_bytes) {
  const std::string key = std::format("b70 prefix cache v{:d}|{}|{:x}|{:d}|{:d}|{:d}|{:d}", kVersion, id_.model, id_.root,
                                      id_.state_bytes, id_.kv_block_bytes, id_.head_bytes, id_.block);
  const uint64_t lo = disk_checksum(key.data(), key.size(), 1), hi = disk_checksum(key.data(), key.size(), 2);
  std::memcpy(ns_id_, &lo, 8);
  std::memcpy(ns_id_ + 8, &hi, 8);
  ns_ = std::format("{:016x}{:016x}", lo, hi);
  ns_dir_ = cfg_.dir + "/" + ns_;
  std::error_code ec, gone;
  fs::create_directories(ns_dir_, ec);
  if (ec)
    throw std::runtime_error(std::format("--prefix-cache-disk: cannot create {} ({}); name a directory this user can "
                                         "write to", ns_dir_, ec.message()));
  const std::string note = ns_dir_ + "/namespace.txt";
  if (!fs::exists(note, ec)) {   // for a person looking in the directory
    std::ofstream(note) << std::format("model {}\nroot {:x}\nstate {:d} B, kv block {:d} B, head {:d} B, block {:d}\n",
                                       id_.model, id_.root, id_.state_bytes, id_.kv_block_bytes, id_.head_bytes,
                                       id_.block);
  }
  for (fs::directory_iterator d(ns_dir_, ec), end; !ec && d != end; d.increment(ec))   // a crash's half-written files
    if (ends_with(d->path().filename().string(), ".tmp")) fs::remove(d->path(), gone);
  prune_wanted_ = true;   // the first look at the directory, from its own thread
  writer_ = std::thread([this] { run_writer(); });
  pruner_ = std::thread([this] { run_pruner(); });
}

PrefixDisk::~PrefixDisk() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  writer_cv_.notify_all();
  pruner_cv_.notify_all();
  writer_.join();
  pruner_.join();
}

void PrefixDisk::note_once(std::atomic<bool>& said, const std::string& what) {
  if (!said.exchange(true)) std::print(stderr, "prefix cache disk: {}\n", what);
}

bool PrefixDisk::read_header(int fd, uint64_t file_bytes, DiskMeta& m, uint64_t& payload_sum,
                             uint64_t& payload_at) const {
  FileHeader h;
  if (file_bytes < sizeof h || !pread_all(fd, &h, sizeof h, 0)) return false;
  if (std::memcmp(h.magic, kMagic, 8) != 0 || h.version != kVersion || std::memcmp(h.ns, ns_id_, 16) != 0 ||
      h.root != id_.root || h.kind > 1 || h.n_ids > kMaxIds || h.end < h.begin || h.state_bytes > file_bytes ||
      h.kv_bytes > file_bytes)
    return false;
  const uint64_t at = sizeof h + sizeof(uint32_t) * uint64_t(h.n_ids);
  if (at + h.state_bytes + h.kv_bytes != file_bytes) return false;   // truncated or padded
  m.ids.resize(h.n_ids);
  if (!pread_all(fd, m.ids.data(), m.ids.size() * sizeof(uint32_t), sizeof h)) return false;
  const uint64_t sum = disk_checksum(m.ids.data(), m.ids.size() * sizeof(uint32_t),
                                     disk_checksum(&h, offsetof(FileHeader, header_sum)));
  if (sum != h.header_sum) return false;
  m.is_block = h.kind == 0;
  m.begin = h.begin;
  m.end = h.end;
  m.id = h.id;
  m.parent_id = h.parent_id;
  m.state_bytes = h.state_bytes;
  m.kv_bytes = h.kv_bytes;
  m.head = (h.flags & 1) != 0;
  m.anywhere = (h.flags & 2) != 0;
  m.ring_from = h.ring_from;
  payload_sum = h.payload_sum;
  payload_at = at;
  return true;
}

std::vector<PrefixDisk::File> PrefixDisk::scan() {
  std::vector<File> out;
  std::error_code ec, stat_ec, gone;
  for (fs::directory_iterator d(ns_dir_, ec), end; !ec && d != end; d.increment(ec)) {
    const std::string name = d->path().filename().string();
    if (!ends_with(name, ".kv")) continue;
    File f;
    f.name = name;
    f.bytes = d->file_size(stat_ec);
    const int fd = ::open(d->path().c_str(), O_RDONLY | O_CLOEXEC);
    uint64_t sum = 0, at = 0;
    const bool ok = fd >= 0 && !stat_ec && read_header(fd, f.bytes, f.meta, sum, at) && disk_file_name(f.meta) == name;
    if (fd >= 0) ::close(fd);
    if (ok) out.push_back(std::move(f));
    else fs::remove(d->path(), gone);
  }
  return out;
}

bool PrefixDisk::write(const std::string& name, const DiskMeta& meta, const void* state, const void* kv, void* token,
                       bool past_queue) {
  const size_t bytes = sizeof(FileHeader) + sizeof(uint32_t) * meta.ids.size() + meta.state_bytes + meta.kv_bytes;
  if (bytes > cap_) {
    note_once(said_big_, std::format("an entry of {:.1f} MB is larger than the whole cap ({:.1f} GB); entries that size "
                                     "are not written", bytes / 1e6, cap_ / 1e9));
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!past_queue &&
        (queued_writes_ >= cfg_.queue_writes || (queued_bytes_ != 0 && queued_bytes_ + bytes > kMaxQueuedBytes))) {
      note_once(said_queue_, "the write queue is full (the disk is slower than the stores); entries that do not fit are "
                             "skipped and stay in RAM only");
      return false;
    }
    Task t;
    t.is_write = true;
    t.name = name;
    t.meta = meta;
    t.state = state;
    t.kv = kv;
    t.token = token;
    t.bytes = bytes;
    t.counted = !past_queue;
    tasks_.push_back(std::move(t));
    if (!past_queue) {
      ++queued_writes_;
      queued_bytes_ += bytes;
    }
  }
  writer_cv_.notify_one();
  return true;
}

void PrefixDisk::touch(const std::string& name) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (touching_.size() >= kMaxTouches || !touching_.insert(name).second) return;
    Task t;
    t.name = name;
    tasks_.push_back(std::move(t));
  }
  writer_cv_.notify_one();
}

void PrefixDisk::remove(const std::string& name) { ::unlink(path(name).c_str()); }

bool PrefixDisk::write_file(const Task& t) {
  const DiskMeta& m = t.meta;
  FileHeader h{};
  std::memcpy(h.magic, kMagic, 8);
  h.version = kVersion;
  h.kind = m.is_block ? 0 : 1;
  std::memcpy(h.ns, ns_id_, 16);
  h.root = id_.root;
  h.id = m.id;
  h.parent_id = m.parent_id;
  h.begin = m.begin;
  h.end = m.end;
  h.n_ids = uint32_t(m.ids.size());
  h.flags = (m.head ? 1 : 0) | (m.anywhere ? 2 : 0);
  h.ring_from = m.ring_from;
  h.state_bytes = m.state_bytes;
  h.kv_bytes = m.kv_bytes;
  h.payload_sum = disk_checksum(t.kv, m.kv_bytes, disk_checksum(t.state, m.state_bytes));
  h.header_sum = disk_checksum(m.ids.data(), m.ids.size() * sizeof(uint32_t),
                               disk_checksum(&h, offsetof(FileHeader, header_sum)));
  struct statvfs v{};
  if (::statvfs(ns_dir_.c_str(), &v) == 0 && uint64_t(v.f_bavail) * v.f_frsize < t.bytes + kWriteHeadroom) {
    note_once(said_write_, std::format("{} is almost full ({:.1f} GB free); entries are not written until the pruner or "
                                       "you free space", cfg_.dir, double(uint64_t(v.f_bavail) * v.f_frsize) / 1e9));
    {
      std::lock_guard<std::mutex> lock(mu_);
      prune_wanted_ = true;
    }
    pruner_cv_.notify_one();
    return false;
  }
  const std::string tmp = path("." + t.name + ".tmp");
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  int err = 0;
  bool ok = fd >= 0;
  if (!ok) err = errno;
  if (ok && !(write_all(fd, &h, sizeof h) && write_all(fd, m.ids.data(), m.ids.size() * sizeof(uint32_t)) &&
              (m.state_bytes == 0 || write_all(fd, t.state, m.state_bytes)) &&
              (m.kv_bytes == 0 || write_all(fd, t.kv, m.kv_bytes)))) {
    ok = false;
    err = errno;
  }
  // The data reaches the disk before the name does (a crash must not leave a renamed file with holes), and the page
  // cache does not keep a second copy of what the pinned store holds.
  if (ok && ::fdatasync(fd) != 0) {
    ok = false;
    err = errno;
  }
  if (fd >= 0) {
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
  if (ok && ::rename(tmp.c_str(), path(t.name).c_str()) != 0) {
    ok = false;
    err = errno;
  }
  if (!ok) {
    ::unlink(tmp.c_str());
    note_once(said_write_, std::format("writing {} failed ({}); entries that cannot be written stay in RAM only",
                                       cfg_.dir, std::strerror(err)));
  }
  return ok;
}

void PrefixDisk::run_writer() {
  std::unique_lock<std::mutex> lock(mu_);
  for (;;) {
    writer_cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
    if (tasks_.empty()) return;   // stopping, and everything queued is written
    Task t = std::move(tasks_.front());
    tasks_.pop_front();
    busy_ = true;
    if (!t.is_write) touching_.erase(t.name);
    lock.unlock();
    bool ok = false;
    if (t.is_write) ok = write_file(t);
    else ::utimensat(AT_FDCWD, path(t.name).c_str(), nullptr, 0);
    lock.lock();
    busy_ = false;
    if (t.is_write) {
      if (t.counted) {
        --queued_writes_;
        queued_bytes_ -= t.bytes;
      }
      done_.push_back({t.token, ok});
      if (ok && held_.fetch_add(t.bytes) + t.bytes > cap_) {
        prune_wanted_ = true;
        pruner_cv_.notify_one();
      }
    }
    if (tasks_.empty()) idle_cv_.notify_all();
  }
}

void PrefixDisk::prune() {
  std::vector<Listed> files = list_files(cfg_.dir);
  uint64_t total = 0;
  const auto now = fs::file_time_type::clock::now();
  std::error_code ec;
  std::vector<Listed*> kv;
  for (Listed& f : files) {
    if (ends_with(f.name, ".kv")) {
      total += f.bytes;
      kv.push_back(&f);
    } else if (now - f.mtime > kStaleTemporary) {   // another namespace's crash leftovers
      fs::remove(f.path, ec);
    }
  }
  held_ = total;
  if (total <= cap_) return;
  const uint64_t goal = cap_ / 10 * 9;
  std::sort(kv.begin(), kv.end(), [](const Listed* a, const Listed* b) {
    return a->mtime != b->mtime ? a->mtime < b->mtime : a->name < b->name;
  });
  size_t n = 0;
  uint64_t freed = 0;
  std::vector<std::string> own;
  std::unordered_set<std::string> touched;
  for (const Listed* f : kv) {
    if (total <= goal) break;
    if (!fs::remove(f->path, ec) || ec) continue;
    total -= f->bytes;
    freed += f->bytes;
    ++n;
    if (f->ns == ns_) own.push_back(f->name);
    else touched.insert(f->ns);
  }
  for (const std::string& ns : touched) {   // an older model's directory with nothing left but its note
    const fs::path dir = fs::path(cfg_.dir) / ns;
    size_t left = 0;
    for (fs::directory_iterator d(dir, ec), end; !ec && d != end; d.increment(ec))
      if (d->path().filename() != "namespace.txt") ++left;
    if (left == 0) {
      fs::remove(dir / "namespace.txt", ec);
      fs::remove(dir, ec);
    }
  }
  held_ = total;
  {
    std::lock_guard<std::mutex> lock(mu_);
    pruned_.insert(pruned_.end(), own.begin(), own.end());
  }
  std::print(stderr, "prefix cache disk: pruned {:d} files ({:.1f} GB, oldest first) to stay under the {:.1f} GB cap\n", n,
             freed / 1e9, cap_ / 1e9);
}

void PrefixDisk::run_pruner() {
  std::unique_lock<std::mutex> lock(mu_);
  for (;;) {
    pruner_cv_.wait(lock, [this] { return stop_ || prune_wanted_; });
    if (stop_) return;
    prune_wanted_ = false;
    lock.unlock();
    prune();
    lock.lock();
  }
}

void PrefixDisk::reap(std::vector<Done>& done, std::vector<std::string>& pruned) {
  std::lock_guard<std::mutex> lock(mu_);
  done.insert(done.end(), done_.begin(), done_.end());
  done_.clear();
  pruned.insert(pruned.end(), pruned_.begin(), pruned_.end());
  pruned_.clear();
}

PrefixDisk::Read PrefixDisk::read(const std::string& name, const DiskMeta& want, void* state, void* kv) {
  const std::string file = path(name);
  const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ENOENT) return Read::Missing;
    ::unlink(file.c_str());
    return Read::Bad;
  }
  struct stat st{};
  DiskMeta got;
  uint64_t sum = 0, at = 0;
  bool ok = ::fstat(fd, &st) == 0 && read_header(fd, uint64_t(st.st_size), got, sum, at);
  // Every field the entry is found by, and the ids themselves: a file under a name it does not belong to (a hash
  // collision, a moved file) is a miss, never another prompt's KV.
  ok = ok && got.is_block == want.is_block && got.begin == want.begin && got.end == want.end &&
       got.id == want.id && got.parent_id == want.parent_id && got.state_bytes == want.state_bytes &&
       got.kv_bytes == want.kv_bytes && got.head == want.head && got.anywhere == want.anywhere &&
       got.ids == want.ids;
  ok = ok && (want.state_bytes == 0 || pread_all(fd, state, want.state_bytes, at)) &&
       (want.kv_bytes == 0 || pread_all(fd, kv, want.kv_bytes, at + want.state_bytes));
  ok = ok && disk_checksum(kv, want.kv_bytes, disk_checksum(state, want.state_bytes)) == sum;
  ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
  if (ok) return Read::Ok;
  ::unlink(file.c_str());
  return Read::Bad;
}

void PrefixDisk::forget() {
  {
    std::unique_lock<std::mutex> lock(mu_);
    idle_cv_.wait(lock, [this] { return tasks_.empty() && !busy_; });
  }
  std::error_code ec, gone;
  for (fs::directory_iterator d(ns_dir_, ec), end; !ec && d != end; d.increment(ec))
    if (ends_with(d->path().filename().string(), ".kv")) fs::remove(d->path(), gone);
  held_ = 0;
}

}  // namespace server
