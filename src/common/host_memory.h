#pragma once
// The host memory this process may still take, and the rule every model's pinned host memory follows (the prefix cache,
// Flash-Next's n-gram table, the experts' mirrors).
//
// The driver may move pinned host buffers to swap when the machine runs short of memory, and it stops the process's
// queues on a card until every buffer is back. So the server keeps kHostKept free when it sizes the prefix cache, and
// gives parts of the cache back while it runs once less than kHostLow is left (PrefixCache::ease).
//
// What is free: MemAvailable, and under a cgroup limit (a container's, a systemd unit's) no more than the limit leaves.
// Header-only and device-free; the readers take their root directories, so a test gives its own files.
#include <algorithm>
#include <cstdint>
#include <format>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <unistd.h>

namespace common {

struct HostMemory {
  uint64_t total = 0;       // bytes; MemTotal, or the cgroup's limit below it
  uint64_t available = 0;   // bytes; MemAvailable (Linux), else `total`; at most what the cgroup's limit leaves
  bool known = false;
};
struct HostSwap {
  uint64_t moved = 0;   // bytes the machine swapped in and out since it started
};

inline constexpr uint64_t kHostKept = uint64_t(8) << 30;
inline constexpr uint64_t kHostLow = uint64_t(4) << 30;

// MemTotal / MemAvailable from /proc/meminfo's text ("MemTotal:  131900000 kB").
inline HostMemory parse_meminfo(const std::string& text) {
  HostMemory m;
  std::istringstream in(text);
  std::string key, unit;
  uint64_t kb = 0;
  bool have_total = false, have_avail = false;
  while (in >> key >> kb) {
    std::getline(in, unit);
    if (key == "MemTotal:") {
      m.total = kb * 1024;
      have_total = true;
    } else if (key == "MemAvailable:") {
      m.available = kb * 1024;
      have_avail = true;
    }
  }
  m.known = have_total && have_avail;
  return m;
}

namespace detail {
inline std::string text_of(const std::string& path) {
  std::ifstream f(path);
  std::stringstream s;
  if (f) s << f.rdbuf();
  return s.str();
}
// A "key value" line's value; a file of one number has an empty key. None: absent, or "max".
inline std::optional<uint64_t> value_of(const std::string& text, const std::string& key = "") {
  std::istringstream in(text);
  std::string word;
  while (in >> word) {
    if (key.empty() || word == key) {
      if (!key.empty() && !(in >> word)) return std::nullopt;
      if (word.empty() || word.find_first_not_of("0123456789") != std::string::npos) return std::nullopt;
      return std::stoull(word);
    }
  }
  return std::nullopt;
}
}  // namespace detail

// `m` under the limits of the process's cgroup (v2) and those above it: a limit leaves itself less what the group uses,
// its file pages not counted (they go first). Only the limits of a group charged with `ours` bytes or more.
inline HostMemory under_cgroup(HostMemory m, uint64_t ours, const std::string& proc, const std::string& root) {
  using detail::text_of, detail::value_of;
  std::istringstream lines(text_of(proc + "/self/cgroup"));
  std::string line, path;
  while (std::getline(lines, line))
    if (line.starts_with("0::")) path = line.substr(3);
  while (path.ends_with('/')) path.pop_back();
  for (;;) {
    const std::string dir = root + path + "/";
    const std::string stat = text_of(dir + "memory.stat");
    for (const char* name : {"memory.max", "memory.high"}) {
      const auto limit = value_of(text_of(dir + name)), used = value_of(text_of(dir + "memory.current"));
      if (!limit || !used || *used < ours) continue;
      const uint64_t files = value_of(stat, "active_file").value_or(0) + value_of(stat, "inactive_file").value_or(0);
      const uint64_t held = *used - std::min(*used, files);
      m.total = std::min(m.total, *limit);
      m.available = std::min(m.available, *limit - std::min(*limit, held));
    }
    if (path.empty()) return m;
    path.resize(path.rfind('/') == std::string::npos ? 0 : path.rfind('/'));
  }
}

// `ours`: bytes the process holds and may give back. A group that uses less was not charged with them (the kernel charges
// locked pages, not the driver's buffers), so giving them back would not help it, and its limit is left out.
inline HostMemory host_memory(uint64_t ours = 0, const std::string& proc = "/proc",
                              const std::string& cgroup = "/sys/fs/cgroup") {
  if (const HostMemory m = parse_meminfo(detail::text_of(proc + "/meminfo")); m.known)
    return under_cgroup(m, ours, proc, cgroup);
  // Not Linux (a host build): the total only, and nothing about what is free.
  const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
  HostMemory m;
  if (pages > 0 && page > 0) {
    m.total = uint64_t(pages) * uint64_t(page);
    m.available = m.total;
    m.known = true;
  }
  return m;
}

inline HostSwap host_swap(const std::string& proc = "/proc") {
  const std::string text = detail::text_of(proc + "/vmstat");
  const uint64_t pages = detail::value_of(text, "pswpin").value_or(0) + detail::value_of(text, "pswpout").value_or(0);
  return {pages * uint64_t(std::max(sysconf(_SC_PAGESIZE), 1L))};
}

// Whether memory is short, look by look: less than kHostLow is free, or less than kHostKept while the machine swaps.
class HostPressure {
 public:
  explicit HostPressure(uint64_t low = kHostLow) : low_(low) {}
  void set_low(uint64_t low) { low_ = low; }
  uint64_t low() const { return low_; }
  bool look(const HostMemory& m, const HostSwap& s) {
    const bool swaps = seen_ && s.moved > last_ + (uint64_t(16) << 20);
    last_ = s.moved;
    seen_ = true;
    return m.known && (m.available < low_ || (swaps && m.available < kHostKept));
  }

 private:
  uint64_t low_ = kHostLow;
  uint64_t last_ = 0;
  bool seen_ = false;
};

// What to do when a card waited for host memory, with what is free now.
inline std::string host_memory_advice(const HostMemory& m = host_memory()) {
  const std::string free =
      m.known ? std::format("{:.1f} of {:.0f} GiB are free now", double(m.available) / double(uint64_t(1) << 30),
                            double(m.total) / double(uint64_t(1) << 30))
              : std::string("what is free is not known");
  return "when the machine runs short of memory, the driver stops a card while it moves the server's host buffers to swap "
         "and back (" + free + "): give the server a smaller --prefix-cache-gb, or stop other programs beside it";
}

// What to change where a step or a prompt chunk came too late and cost a request its state (`error`: the call's): the
// drive of the n-gram table, else the memory whose shortage stops a card.
inline std::string late_advice(const std::string& error) {
  return error.find("n-gram table") != std::string::npos
             ? "keep other programs off the model's drive, or move the model to a faster one"
             : host_memory_advice();
}

}  // namespace common
