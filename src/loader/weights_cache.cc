#include "loader/weights_cache.h"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace loader {
namespace {

namespace fs = std::filesystem;

// Bumped when a piece's field order or a header changes.
constexpr int kFormat = 1;
constexpr size_t kBuffer = size_t(8) << 20;

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (const unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

// The checkpoint a snapshot folder holds: `org--name` for the hub cache's models--org--name/snapshots/<revision>,
// else the folder's own name.
std::string checkpoint_name(const std::string& snapshot) {
  fs::path p = fs::path(snapshot).lexically_normal();
  if (p.filename().empty()) p = p.parent_path();
  const std::string repo = p.parent_path().parent_path().filename().string();
  if (p.parent_path().filename() == "snapshots" && repo.starts_with("models--")) return repo.substr(8);
  return p.filename().string();
}

std::string read_text(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

}  // namespace

WeightsCache::WeightsCache(const std::string& dir, const std::string& name, const std::string& snapshot,
                           const std::string& layout, const std::string& source)
    : dir_(dir) {
  if (dir_.empty()) return;
  name_ = name + "-" + checkpoint_name(snapshot);
  std::vector<std::string> files;
  for (const fs::directory_entry& e : fs::directory_iterator(snapshot)) {
    struct stat st {};
    if (::stat(e.path().c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;   // follows the hub's blob links
    files.push_back(std::format("file {} {} {}", e.path().filename().string(), st.st_size, st.st_mtim.tv_sec));
  }
  std::sort(files.begin(), files.end());
  key_ = std::format("format {}\nsource {}\nlayout {}\nsnapshot {}\n", kFormat, source, layout, snapshot);
  for (const std::string& f : files) key_ += f + "\n";
  path_ = (fs::path(dir_) / std::format("{}-{:016x}", name_, fnv1a(key_))).string();
  hit_ = fs::exists(fs::path(path_) / "complete") && read_text(fs::path(path_) / "key.txt") == key_;
  if (hit_) return;
  // a miss: this checkpoint and layout's entries out (a partial one, an older key), and those named without a
  // checkpoint (`<caller's name>-<hex>`), then this one's key
  fs::create_directories(dir_);
  for (const fs::directory_entry& e : fs::directory_iterator(dir_)) {
    const std::string n = e.path().filename().string();
    for (const std::string& m : {name_, name})
      if (e.is_directory() && n.size() == m.size() + 17 && n.starts_with(m + "-")) fs::remove_all(e.path());
  }
  fs::create_directories(path_);
  std::ofstream(fs::path(path_) / "key.txt", std::ios::binary) << key_;
}

void WeightsCache::finish() const {
  std::ofstream f(fs::path(path_) / "complete", std::ios::binary);
  f << "complete\n";
  if (!f) throw std::runtime_error("--weights-cache: cannot write " + path_ + "/complete");
}

WeightsCache::Writer::Writer(const WeightsCache& c, const std::string& piece)
    : tmp_(c.path_ + "/" + piece + ".bin.tmp"), path_(c.path_ + "/" + piece + ".bin") {
  f_ = std::fopen(tmp_.c_str(), "wb");
  if (!f_) throw std::runtime_error("--weights-cache: cannot write " + tmp_);
  std::setvbuf(f_, nullptr, _IOFBF, kBuffer);
}

WeightsCache::Writer::~Writer() {
  if (f_) std::fclose(f_);
}

void WeightsCache::Writer::put(const void* p, size_t n) {
  if (n && std::fwrite(p, 1, n, f_) != n) throw std::runtime_error("--weights-cache: writing " + tmp_ + " failed");
}

void WeightsCache::Writer::close() {
  const int rc = std::fclose(f_);
  f_ = nullptr;
  if (rc != 0) throw std::runtime_error("--weights-cache: writing " + tmp_ + " failed");
  fs::rename(tmp_, path_);
}

WeightsCache::Reader::Reader(const WeightsCache& c, const std::string& piece) : path_(c.path_ + "/" + piece + ".bin") {
  f_ = std::fopen(path_.c_str(), "rb");
  if (!f_) throw std::runtime_error("--weights-cache: cannot read " + path_);
  std::setvbuf(f_, nullptr, _IOFBF, kBuffer);
}

WeightsCache::Reader::~Reader() {
  if (f_) std::fclose(f_);
}

void WeightsCache::Reader::get(void* p, size_t n) {
  if (n && std::fread(p, 1, n, f_) != n)
    throw std::runtime_error("--weights-cache: " + path_ + " is shorter than its fields (remove the entry's folder)");
}

void WeightsCache::Reader::close() {
  const bool end = std::fgetc(f_) == EOF;
  std::fclose(f_);
  f_ = nullptr;
  if (!end) throw std::runtime_error("--weights-cache: " + path_ + " is longer than its fields (remove the entry's folder)");
}

}  // namespace loader
