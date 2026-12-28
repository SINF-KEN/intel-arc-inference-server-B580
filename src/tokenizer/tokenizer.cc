#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "tokenizer/b70_tok.h"

namespace tok {
namespace {

[[noreturn]] void fail(const char* what) {
  throw std::runtime_error(std::string("tok::Tokenizer::") + what + ": " +
                           b70_tok_last_error());
}

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
  if (b70_tok_new(path.c_str(), &h_) != 0) fail("Tokenizer");
}

Tokenizer::~Tokenizer() { b70_tok_free(h_); }

uint32_t Tokenizer::vocab_size() const { return b70_tok_vocab_size(h_); }

std::vector<uint32_t> Tokenizer::encode(std::string_view text, bool add_special, bool replace_invalid_utf8) const {
  uint32_t* ids = nullptr;
  size_t n = 0;
  if (b70_tok_encode(h_, text.data(), text.size(), add_special, replace_invalid_utf8, &ids, &n) != 0) {
    fail("encode");
  }
  std::vector<uint32_t> out(ids, ids + n);
  b70_tok_free_buf(ids, n, 1);
  return out;
}

std::vector<uint32_t> Tokenizer::encode_plain(std::string_view text) const {
  uint32_t* ids = nullptr;
  size_t n = 0;
  if (b70_tok_encode_plain(h_, text.data(), text.size(), &ids, &n) != 0) fail("encode_plain");
  std::vector<uint32_t> out(ids, ids + n);
  b70_tok_free_buf(ids, n, 1);
  return out;
}

std::vector<uint32_t> Tokenizer::encode_offsets(std::string_view text,
                                                std::vector<std::pair<uint32_t, uint32_t>>& offsets) const {
  uint32_t* ids = nullptr;
  uint32_t* at = nullptr;
  size_t n = 0;
  if (b70_tok_encode_offsets(h_, text.data(), text.size(), &ids, &at, &n) != 0) fail("encode_offsets");
  std::vector<uint32_t> out(ids, ids + n);
  offsets.resize(n);
  for (size_t i = 0; i < n; ++i) offsets[i] = {at[2 * i], at[2 * i + 1]};
  b70_tok_free_buf(ids, n, 1);
  b70_tok_free_buf(at, 2 * n, 1);
  return out;
}

std::vector<uint32_t> Tokenizer::encode_extending(std::string_view text, Memo& memo) const {
  const size_t shared = size_t(std::mismatch(text.begin(), text.end(), memo.text.begin(), memo.text.end()).first -
                               text.begin());
  const size_t margin = b70_tok_longest_added(h_);
  const auto kept = std::upper_bound(memo.splits.begin(), memo.splits.end(), shared, [margin](size_t s, const auto& p) {
    return s < p.first + margin;
  });
  const size_t from = kept == memo.splits.begin() ? 0 : std::prev(kept)->first;
  const size_t ids_kept = kept == memo.splits.begin() ? 0 : std::prev(kept)->second;
  const std::string_view tail = text.substr(from);
  uint32_t* ids = nullptr;
  uint32_t* ends = nullptr;
  size_t n = 0;
  if (b70_tok_encode_ends(h_, tail.data(), tail.size(), &ids, &ends, &n) != 0) {
    memo = Memo{};
    fail("encode_extending");
  }
  memo.splits.erase(kept, memo.splits.end());
  memo.ids.resize(ids_kept);
  for (size_t i = 0; i < n; ++i) {
    memo.ids.push_back(ids[i]);
    if (ends[i] != 0) memo.splits.emplace_back(from + ends[i], memo.ids.size());
  }
  b70_tok_free_buf(ids, n, 1);
  b70_tok_free_buf(ends, n, 1);
  memo.text.assign(text);
  return memo.ids;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids, bool skip_special) const {
  char* s = nullptr;
  size_t n = 0;
  if (b70_tok_decode(h_, ids.data(), ids.size(), skip_special ? 1 : 0, &s, &n) != 0) {
    fail("decode");
  }
  std::string out(s, n);
  b70_tok_free_buf(s, n, 0);
  return out;
}

std::string Tokenizer::id_to_token(uint32_t id) const {
  char* s = nullptr;
  size_t n = 0;
  if (b70_tok_id_to_token(h_, id, &s, &n) != 0) fail("id_to_token");
  std::string out(s, n);
  b70_tok_free_buf(s, n, 0);
  return out;
}

std::optional<uint32_t> Tokenizer::token_to_id(std::string_view t) const {
  const int64_t id = b70_tok_token_to_id(h_, t.data(), t.size());
  if (id < 0) return std::nullopt;
  return uint32_t(id);
}

void Tokenizer::serial() { b70_tok_serial(h_); }

bool Tokenizer::byte_level() const { return b70_tok_byte_level(h_) != 0; }

// The gate checkpoint's tokenizer, resolved the way the Hugging Face cache
// itself resolves: $HF_HOME, else $HOME/.cache/huggingface. No home directory
// is baked in, so the same binary works for any user on any machine. (The tests'
// default; the servers read the model directory's own tokenizer.json, and a test
// that needs another file takes its path as an argument.)
std::string default_tokenizer_json() {
  std::string root;
  if (const char* hf = std::getenv("HF_HOME")) {
    root = hf;
  } else if (const char* home = std::getenv("HOME")) {
    root = std::string(home) + "/.cache/huggingface";
  } else {
    root = ".cache/huggingface";
  }
  return root +
         "/hub/models--urakozz--Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ/snapshots/84575a18f209992ef96d819b31f924b489e3d55d/tokenizer.json";
}

}  // namespace tok
