#include "server/thinking_sign.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <random>
#include <system_error>
#include <tuple>

#include "server/sha256.h"

namespace server {
namespace {

namespace fs = std::filesystem;

constexpr size_t kKeyBytes = 32, kIdsHash = 32, kTextHash = 16, kMac = 32;
constexpr size_t kSignatureBytes = 1 + kIdsHash + kTextHash + kMac;

std::string bytes_of(const std::array<uint8_t, 32>& d, size_t n) {
  return std::string(reinterpret_cast<const char*>(d.data()), n);
}

std::string hex(const std::string& bytes) {
  std::string out;
  for (unsigned char c : bytes) out += std::format("{:02x}", c);
  return out;
}

std::string ids_bytes(const std::vector<uint32_t>& ids) {
  std::string out;
  out.reserve(4 * ids.size());
  for (uint32_t id : ids)
    for (int b = 0; b < 4; ++b) out += static_cast<char>((id >> (8 * b)) & 0xFF);
  return out;
}

std::string ids_hash(const std::vector<uint32_t>& ids) {
  const std::string b = ids_bytes(ids);
  return bytes_of(sha256(b.data(), b.size()), kIdsHash);
}

std::string text_hash(const std::string& text) { return bytes_of(sha256(text.data(), text.size()), kTextHash); }

// The bytes the MAC covers: the fingerprint (length first, so no two fields run into each other), then the version byte,
// the ids hash and the text hash.
std::string mac_input(const std::string& fingerprint, const std::string& ids_h, const std::string& text_h) {
  std::string m;
  const uint32_t n = static_cast<uint32_t>(fingerprint.size());
  for (int b = 0; b < 4; ++b) m += static_cast<char>((n >> (8 * b)) & 0xFF);
  m += fingerprint;
  m += static_cast<char>(ThinkingSigner::kVersion);
  m += ids_h;
  m += text_h;
  return m;
}

bool same(const std::string& a, const std::string& b) {   // constant time in the length
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  return diff == 0;
}

std::string random_key() {
  std::string key(kKeyBytes, '\0');
  std::ifstream urandom("/dev/urandom", std::ios::binary);
  if (urandom.read(key.data(), static_cast<std::streamsize>(key.size()))) return key;
  std::random_device rd;
  for (char& c : key) c = static_cast<char>(rd() & 0xFF);
  return key;
}

// The install's key: read from `path`, or written there (0600, never over an existing file) when it is missing.
std::string load_key(const std::string& path) {
  for (int attempt = 0; attempt < 2; ++attempt) {
    std::ifstream in(path, std::ios::binary);
    if (in) {
      std::string key((std::istreambuf_iterator<char>(in)), {});
      if (key.size() != kKeyBytes)
        throw std::runtime_error(path + " is not a 32-byte key (move it away and the server writes a new one)");
      return key;
    }
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
      if (errno == EEXIST) continue;   // another server wrote it first: read that one
      throw std::runtime_error(std::format("cannot write {}: {}", path, std::strerror(errno)));
    }
    const std::string key = random_key();
    const bool ok = ::write(fd, key.data(), key.size()) == static_cast<ssize_t>(key.size());
    ::close(fd);
    if (!ok) throw std::runtime_error("cannot write " + path);
    return key;
  }
  throw std::runtime_error("cannot read " + path);
}

}  // namespace

std::array<uint8_t, 32> hmac_sha256(const std::string& key, const std::string& message) {
  std::string k = key.size() > 64 ? bytes_of(sha256(key.data(), key.size()), 32) : key;
  k.resize(64, '\0');
  std::string inner(64, '\0'), outer(64, '\0');
  for (size_t i = 0; i < 64; ++i) {
    inner[i] = static_cast<char>(k[i] ^ 0x36);
    outer[i] = static_cast<char>(k[i] ^ 0x5c);
  }
  inner += message;
  outer += bytes_of(sha256(inner.data(), inner.size()), 32);
  return sha256(outer.data(), outer.size());
}

std::string base64_encode(const std::string& bytes) {
  static const char* const kAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  size_t i = 0;
  for (; i + 2 < bytes.size(); i += 3) {
    const uint32_t v = uint32_t(uint8_t(bytes[i])) << 16 | uint32_t(uint8_t(bytes[i + 1])) << 8 | uint8_t(bytes[i + 2]);
    for (int s = 18; s >= 0; s -= 6) out += kAlphabet[(v >> s) & 63];
  }
  if (i < bytes.size()) {
    const bool two = i + 1 < bytes.size();
    const uint32_t v = uint32_t(uint8_t(bytes[i])) << 16 | (two ? uint32_t(uint8_t(bytes[i + 1])) << 8 : 0);
    out += kAlphabet[(v >> 18) & 63];
    out += kAlphabet[(v >> 12) & 63];
    out += two ? kAlphabet[(v >> 6) & 63] : '=';
    out += '=';
  }
  return out;
}

bool base64_decode(const std::string& text, std::string& bytes) {
  bytes.clear();
  if (text.size() % 4 != 0) return false;
  const auto value = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  for (size_t i = 0; i < text.size(); i += 4) {
    const bool last = i + 4 == text.size();
    const int pad = last ? (text[i + 3] == '=') + (text[i + 2] == '=' && text[i + 3] == '=') : 0;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const int d = k >= 4 - pad ? 0 : value(text[i + k]);
      if (d < 0) return false;
      v = v << 6 | static_cast<uint32_t>(d);
    }
    bytes += static_cast<char>((v >> 16) & 0xFF);
    if (pad < 2) bytes += static_cast<char>((v >> 8) & 0xFF);
    if (pad < 1) bytes += static_cast<char>(v & 0xFF);
  }
  return true;
}

std::string ThinkingSigner::key_file_problem(const std::string& key_file) {
  std::ifstream in(key_file, std::ios::binary);
  if (!in) return std::format("--thinking-key-file {}: cannot be read ({})", key_file, std::strerror(errno));
  const std::string key((std::istreambuf_iterator<char>(in)), {});
  if (key.size() < kKeyBytes)
    return std::format("--thinking-key-file {}: {:d} bytes, a key needs at least {:d} (head -c 32 /dev/urandom > FILE)",
                       key_file, key.size(), kKeyBytes);
  return {};
}

ThinkingSigner::ThinkingSigner(const std::string& dir, uint64_t cap_bytes, const std::string& key_file) : cap_(cap_bytes) {
  if (!key_file.empty()) {
    if (const std::string why = key_file_problem(key_file); !why.empty()) throw std::runtime_error(why);
    std::ifstream in(key_file, std::ios::binary);
    key_.assign(std::istreambuf_iterator<char>(in), {});
  }
  if (dir.empty()) {
    if (key_.empty()) key_ = random_key();
    return;
  }
  try {
    std::error_code ec;
    fs::create_directories(fs::path(dir) / "ids", ec);
    if (ec) throw std::runtime_error(std::format("cannot create {}: {}", (fs::path(dir) / "ids").string(), ec.message()));
    ::chmod(dir.c_str(), 0700);
    if (key_.empty()) key_ = load_key((fs::path(dir) / "key").string());
    dir_ = (fs::path(dir) / "ids").string();
    std::vector<std::tuple<fs::file_time_type, std::string, uint64_t>> found;
    for (const auto& e : fs::directory_iterator(dir_)) {
      const std::string name = e.path().filename().string();
      if (!e.is_regular_file() || name.size() != 64) continue;   // a .tmp a stopped write left is not counted
      found.emplace_back(e.last_write_time(), name, e.file_size());
    }
    std::ranges::sort(found);
    for (const auto& [t, name, size] : found) {
      files_.emplace_back(name, size);
      bytes_ += size;
    }
    prune();
  } catch (const std::exception& error) {
    if (key_file.empty()) {
      warning_ = std::string(error.what()) + ": thinking blocks are signed with a key for this run only, and a block " +
                 "that comes back is restored from its text";
      key_ = random_key();
    } else {
      warning_ = std::string(error.what()) + ": thinking blocks that come back are restored from their text";
    }
    dir_.clear();
  }
}

std::string ThinkingSigner::ids_path(const std::string& hex_name) const { return dir_ + "/" + hex_name; }

void ThinkingSigner::prune() {
  while (bytes_ > cap_ && !files_.empty()) {
    std::error_code ec;
    fs::remove(ids_path(files_.front().first), ec);
    bytes_ -= files_.front().second;
    files_.pop_front();
  }
}

std::string ThinkingSigner::sign(const std::string& fingerprint, const std::vector<uint32_t>& ids,
                                 const std::string& text) {
  const std::string ids_h = ids_hash(ids), text_h = text_hash(text);
  const std::string mac = bytes_of(hmac_sha256(key_, mac_input(fingerprint, ids_h, text_h)), kMac);
  if (!dir_.empty() && !ids.empty()) {
    const std::string name = hex(ids_h);
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    if (!fs::exists(ids_path(name), ec)) {
      std::string bytes;
      const uint32_t n = static_cast<uint32_t>(ids.size());
      for (int b = 0; b < 4; ++b) bytes += static_cast<char>((n >> (8 * b)) & 0xFF);
      bytes += ids_bytes(ids);
      bytes += text;
      const std::string tmp = ids_path(name) + ".tmp";
      bool ok = false;
      {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        ok = static_cast<bool>(out.write(bytes.data(), static_cast<std::streamsize>(bytes.size())));
      }
      if (ok) fs::rename(tmp, ids_path(name), ec);
      if (ok && !ec) {
        files_.emplace_back(name, bytes.size());
        bytes_ += bytes.size();
        prune();
      } else {
        fs::remove(tmp, ec);   // a full disk: the block is still signed, and comes back from its text
      }
    }
  }
  return base64_encode(std::string(1, static_cast<char>(kVersion)) + ids_h + text_h + mac);
}

ThinkingSigner::Restored ThinkingSigner::restore(const std::string& fingerprint, const std::string& signature,
                                                 const std::string& text) {
  Restored r;
  std::string raw;
  if (!base64_decode(signature, raw) || raw.size() != kSignatureBytes || uint8_t(raw[0]) != kVersion) {
    r.why = "its signature is not one this server writes";
    return r;
  }
  const std::string ids_h = raw.substr(1, kIdsHash), text_h = raw.substr(1 + kIdsHash, kTextHash);
  const std::string mac = raw.substr(1 + kIdsHash + kTextHash, kMac);
  if (!same(mac, bytes_of(hmac_sha256(key_, mac_input(fingerprint, ids_h, text_h)), kMac))) {
    r.why = "its signature does not verify (another model's or another server's block)";
    return r;
  }
  if (!dir_.empty()) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::ifstream in(ids_path(hex(ids_h)), std::ios::binary);
    const std::string bytes = in ? std::string((std::istreambuf_iterator<char>(in)), {}) : std::string();
    if (bytes.size() >= 4) {
      uint32_t n = 0;
      for (int b = 0; b < 4; ++b) n |= uint32_t(uint8_t(bytes[b])) << (8 * b);
      if (bytes.size() >= 4 + 4ull * n) {
        std::vector<uint32_t> ids(n);
        for (uint32_t i = 0; i < n; ++i)
          for (int b = 0; b < 4; ++b) ids[i] |= uint32_t(uint8_t(bytes[4 + 4 * i + b])) << (8 * b);
        // the file is the one the signature names (a damaged file is read as gone), and its text the one the
        // signature covers: a file that holds another block's text under the same ids is not this block's
        if (same(ids_hash(ids), ids_h) && same(text_hash(bytes.substr(4 + 4ull * n)), text_h)) {
          r.kind = Restored::FromIds;
          r.ids = std::move(ids);
          r.text = bytes.substr(4 + 4ull * n);
          return r;
        }
      }
    }
  }
  if (same(text_hash(text), text_h)) {
    r.kind = Restored::FromText;
    r.text = text;
    return r;
  }
  r.why = text.empty() ? "its ids are no longer stored and its text was omitted"
                       : "its ids are no longer stored and its text was edited";
  return r;
}

}  // namespace server
