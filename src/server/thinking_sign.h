#pragma once
// The Messages API's thinking signatures (server/anthropic.h). Every thinking block the server writes is signed with
// an HMAC-SHA256 under a key of this install, and the block's token ids are kept in a store beside the key, so a block
// a client sends back is restored from the exact ids the model wrote: the prompt then holds the ids the previous turn
// generated, and the prefix cache hits through them. Pure host code; tested by tests/server/thinking_sign_test.cc.
//
// The directory (b70-serve: the server's state directory's `thinking`, created 0700) holds `key` (32 random bytes,
// 0600, written on first start and read on every later one) and `ids/<64 hex digits>`: one file a block, named by the
// sha256 of its ids, holding the id count (u32), the ids (u32 each, little-endian) and the block's text. Past the
// store's cap the oldest files go first. Several servers behind one load balancer share a key file instead
// (b70-serve's --thinking-key-file): each keeps its own ids, and a block another server signed verifies and comes back
// from its text.
//
// A signature is the base64 of 81 bytes: the version byte (1), the sha256 of the ids (32 bytes; it also names the
// block's store file, so it is the reference to the store entry), the first 16 bytes of the sha256 of the block's
// text, and the HMAC-SHA256 under the key over the model's fingerprint, the version byte, the ids hash and the text
// hash. A block that verifies is the one this install wrote for this model: its ids come from the store while the
// store holds them under the signed text, its text otherwise (when the text the client sent back hashes to the signed
// one). Every thinking block of a reply has ids of its own, so each has its own store file. Anything else -
// an edited text with its ids gone, another model's block, another server's, a signature that does not decode - is
// dropped.

#include <array>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace server {

// HMAC-SHA256 (RFC 2104) of `message` under `key`.
std::array<uint8_t, 32> hmac_sha256(const std::string& key, const std::string& message);
std::string base64_encode(const std::string& bytes);
// Standard base64 with padding; false for anything else.
bool base64_decode(const std::string& text, std::string& bytes);

class ThinkingSigner {
 public:
  static constexpr uint8_t kVersion = 1;
  static constexpr uint64_t kCapBytes = 256ull << 20;   // the store's ids files together

  // `dir` empty, or a directory that cannot be used: a key for this run only and no store (warning() says why when a
  // directory was named). `key_file` not empty: the key is that file's bytes (at least 32), shared by every server that
  // names it, in place of the directory's own; a file that cannot be read or is shorter throws std::runtime_error
  // with one line naming it.
  explicit ThinkingSigner(const std::string& dir, uint64_t cap_bytes = kCapBytes, const std::string& key_file = "");
  // The shared key file's problem (empty: none): what b70-serve refuses to start on.
  static std::string key_file_problem(const std::string& key_file);
  const std::string& warning() const { return warning_; }

  // The block's signature; its ids and text go to the store (a file already there is kept). Safe from several request
  // threads.
  std::string sign(const std::string& fingerprint, const std::vector<uint32_t>& ids, const std::string& text);

  struct Restored {
    enum Kind { Dropped, FromIds, FromText } kind = Dropped;
    std::vector<uint32_t> ids;   // FromIds
    std::string text;            // FromIds: the stored text; FromText: the block's own
    std::string why;             // Dropped: the reason, for the log
  };
  // `text` is the block's thinking as the client sent it back (empty when the reply omitted it).
  Restored restore(const std::string& fingerprint, const std::string& signature, const std::string& text);

 private:
  std::string ids_path(const std::string& hex) const;
  void prune();   // mutex_ held

  std::string key_;
  std::string dir_;   // the ids directory; empty: no store
  std::string warning_;
  uint64_t cap_ = kCapBytes;
  std::mutex mutex_;
  std::deque<std::pair<std::string, uint64_t>> files_;   // oldest first: name, bytes
  uint64_t bytes_ = 0;
};

}  // namespace server
