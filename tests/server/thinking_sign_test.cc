// The Messages API's thinking signatures (server/thinking_sign.h):
//   1. HMAC-SHA256 against RFC 4231's test cases 1 and 2, base64 both ways;
//   2. a signed block restores from its exact ids and its stored text, also with its text omitted;
//   3. tampering drops it: another fingerprint, another install's key, a flipped signature byte, a signature that does
//      not decode, a redacted or empty signature;
//   4. with its store file gone: restored from its text when the text is the signed one, dropped when it was edited
//      or omitted;
//   5. the key persists across a restart of the signer, the oldest files go past the cap, and a directory that cannot
//      be used signs with a key for the run only;
//   6. a shared key file (--thinking-key-file): two servers with their own store directories verify each other's
//      blocks, the other's restored from its text (its ids are in the signer's store only), and a missing or short
//      key file is refused with a line naming it;
//   7. two thinking blocks of one reply restore each as itself, and a signature over another block's ids restores
//      from its own text.
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "server/thinking_sign.h"

namespace {

namespace fs = std::filesystem;
using server::ThinkingSigner;
using Kind = ThinkingSigner::Restored::Kind;

std::string hex(const std::array<uint8_t, 32>& d) {
  static const char* digits = "0123456789abcdef";
  std::string out;
  for (uint8_t b : d) {
    out += digits[b >> 4];
    out += digits[b & 15];
  }
  return out;
}

std::string temp_dir() {
  char t[] = "/tmp/b70_thinking_XXXXXX";
  const char* d = ::mkdtemp(t);
  CHECK(d != nullptr);
  return d;
}

void case_primitives() {
  CHECK_EQ(hex(server::hmac_sha256(std::string(20, '\x0b'), "Hi There")),
           std::string("b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"));
  CHECK_EQ(hex(server::hmac_sha256("Jefe", "what do ya want for nothing?")),
           std::string("5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"));
  for (const std::string s : {"", "f", "fo", "foo", "foob", "fooba", "foobar"}) {
    std::string back;
    CHECK(server::base64_decode(server::base64_encode(s), back));
    CHECK_EQ(back, s);
  }
  CHECK_EQ(server::base64_encode("foobar"), std::string("Zm9vYmFy"));
  CHECK_EQ(server::base64_encode("fo"), std::string("Zm8="));
  std::string out;
  CHECK(!server::base64_decode("Zm9", out));
  CHECK(!server::base64_decode("Zm=v", out));
  CHECK(!server::base64_decode("Z!9v", out));
}

const std::vector<uint32_t> kIds = {151667, 198, 40, 1184, 311, 1349, 279, 1034, 1156, 13};
const std::string kText = "I need to read the file first.";

void case_round_trip() {
  const std::string dir = temp_dir();
  ThinkingSigner signer(dir);
  CHECK(signer.warning().empty());
  const std::string sig = signer.sign("model-a", kIds, kText);
  CHECK(!sig.empty());
  CHECK_EQ(signer.sign("model-a", kIds, kText), sig);   // the same block signs the same

  auto r = signer.restore("model-a", sig, kText);
  CHECK_EQ(r.kind, Kind::FromIds);
  CHECK(r.ids == kIds);
  CHECK_EQ(r.text, kText);
  // display "omitted": the client sends no text back, the store gives it
  r = signer.restore("model-a", sig, "");
  CHECK_EQ(r.kind, Kind::FromIds);
  CHECK_EQ(r.text, kText);
  // an edited text with its ids still stored: the ids (and the stored text) win
  r = signer.restore("model-a", sig, "edited");
  CHECK_EQ(r.kind, Kind::FromIds);
  CHECK_EQ(r.text, kText);

  // the key file: 32 bytes, owner-only
  struct stat st{};
  CHECK(::stat((dir + "/key").c_str(), &st) == 0);
  CHECK_EQ(st.st_size, 32);
  CHECK_EQ(st.st_mode & 0777, 0600u);
  // a restarted server reads the same key: the block still verifies
  ThinkingSigner again(dir);
  CHECK_EQ(again.restore("model-a", sig, kText).kind, Kind::FromIds);
}

void case_tamper() {
  const std::string dir = temp_dir();
  ThinkingSigner signer(dir);
  const std::string sig = signer.sign("model-a", kIds, kText);

  CHECK_EQ(signer.restore("model-b", sig, kText).kind, Kind::Dropped);   // another model's block
  ThinkingSigner other(temp_dir());                                       // another server's key
  CHECK_EQ(other.restore("model-a", sig, kText).kind, Kind::Dropped);
  std::string raw;
  CHECK(server::base64_decode(sig, raw));
  for (size_t at : {size_t(0), size_t(5), size_t(40), raw.size() - 1}) {   // version, ids hash, text hash, MAC
    std::string flipped = raw;
    flipped[at] = static_cast<char>(flipped[at] ^ 1);
    CHECK_EQ(signer.restore("model-a", server::base64_encode(flipped), kText).kind, Kind::Dropped);
  }
  CHECK_EQ(signer.restore("model-a", "not base64!", kText).kind, Kind::Dropped);
  CHECK_EQ(signer.restore("model-a", "", kText).kind, Kind::Dropped);
  CHECK_EQ(signer.restore("model-a", server::base64_encode(raw.substr(0, 40)), kText).kind, Kind::Dropped);
  CHECK(!signer.restore("model-b", sig, kText).why.empty());
}

void case_missing_entry() {
  const std::string dir = temp_dir();
  ThinkingSigner signer(dir);
  const std::string sig = signer.sign("model-a", kIds, kText);
  size_t files = 0;
  for (const auto& e : fs::directory_iterator(dir + "/ids")) {
    fs::remove(e.path());
    ++files;
  }
  CHECK_EQ(files, 1u);
  auto r = signer.restore("model-a", sig, kText);
  CHECK_EQ(r.kind, Kind::FromText);
  CHECK_EQ(r.text, kText);
  CHECK(r.ids.empty());
  CHECK_EQ(signer.restore("model-a", sig, kText + " (edited)").kind, Kind::Dropped);
  CHECK_EQ(signer.restore("model-a", sig, "").kind, Kind::Dropped);

  // a damaged store file is read as gone
  const std::string sig2 = signer.sign("model-a", kIds, kText);
  for (const auto& e : fs::directory_iterator(dir + "/ids")) {
    std::ofstream out(e.path(), std::ios::binary | std::ios::trunc);
    out << "xx";
  }
  CHECK_EQ(signer.restore("model-a", sig2, kText).kind, Kind::FromText);

  // no store at all (no directory): the text decides
  ThinkingSigner run_only("");
  const std::string sig3 = run_only.sign("model-a", kIds, kText);
  CHECK_EQ(run_only.restore("model-a", sig3, kText).kind, Kind::FromText);
  CHECK_EQ(run_only.restore("model-a", sig3, "").kind, Kind::Dropped);
}

void case_cap_and_unusable() {
  const std::string dir = temp_dir();
  // each file: 4 + 4 * 10 ids + the text's 30 bytes = 74 bytes; a cap of 200 keeps two
  ThinkingSigner signer(dir, 200);
  std::vector<std::string> sigs;
  for (uint32_t k = 0; k < 4; ++k) {
    std::vector<uint32_t> ids = kIds;
    ids[0] = k;
    sigs.push_back(signer.sign("m", ids, kText));
  }
  CHECK_EQ(signer.restore("m", sigs[0], "").kind, Kind::Dropped);   // the oldest went
  CHECK_EQ(signer.restore("m", sigs[1], "").kind, Kind::Dropped);
  CHECK_EQ(signer.restore("m", sigs[2], "").kind, Kind::FromIds);
  CHECK_EQ(signer.restore("m", sigs[3], "").kind, Kind::FromIds);

  // a path under a file cannot be a directory: a key for this run, a warning naming it
  const std::string file = temp_dir() + "/plain";
  std::ofstream(file) << "x";
  ThinkingSigner unusable(file + "/thinking");
  CHECK(!unusable.warning().empty());
  const std::string sig = unusable.sign("m", kIds, kText);
  CHECK_EQ(unusable.restore("m", sig, kText).kind, Kind::FromText);
}

void case_shared_key() {
  const std::string key = temp_dir() + "/shared.key";
  {
    std::ofstream out(key, std::ios::binary);
    for (int i = 0; i < 32; ++i) out << static_cast<char>(0xA0 + i);
  }
  CHECK(ThinkingSigner::key_file_problem(key).empty());
  const std::string dir_a = temp_dir(), dir_b = temp_dir();
  ThinkingSigner a(dir_a, ThinkingSigner::kCapBytes, key), b(dir_b, ThinkingSigner::kCapBytes, key);
  CHECK(a.warning().empty() && b.warning().empty());
  CHECK(!fs::exists(dir_a + "/key"));   // the shared key, not one of the directory's own

  const std::string sig = a.sign("model-a", kIds, kText);
  CHECK_EQ(b.sign("model-a", kIds, kText), sig);   // the same key signs the same bytes on every server
  // b wrote the same block too: a fresh pair, where only a holds the ids
  const std::vector<uint32_t> other_ids = {1, 2, 3};
  const std::string text = "Only server A generated this.";
  const std::string sig_a = a.sign("model-a", other_ids, text);
  auto r = a.restore("model-a", sig_a, text);
  CHECK_EQ(r.kind, Kind::FromIds);
  r = b.restore("model-a", sig_a, text);   // the other server: verified, its ids missing, restored from the text
  CHECK_EQ(r.kind, Kind::FromText);
  CHECK_EQ(r.text, text);
  CHECK_EQ(b.restore("model-a", sig_a, text + " edited").kind, Kind::Dropped);
  CHECK_EQ(b.restore("model-a", sig_a, "").kind, Kind::Dropped);   // omitted text and no ids here: nothing to restore
  // a server without the shared key does not verify it
  ThinkingSigner own(temp_dir());
  CHECK_EQ(own.restore("model-a", sig_a, text).kind, Kind::Dropped);
  // a restarted server with the same key file still verifies
  ThinkingSigner b_again(dir_b, ThinkingSigner::kCapBytes, key);
  CHECK_EQ(b_again.restore("model-a", sig_a, text).kind, Kind::FromText);

  // refusals: missing, short
  const std::string missing = temp_dir() + "/none.key";
  CHECK(ThinkingSigner::key_file_problem(missing).find(missing) != std::string::npos);
  bool threw = false;
  try {
    ThinkingSigner refused(temp_dir(), ThinkingSigner::kCapBytes, missing);
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("--thinking-key-file") != std::string::npos;
  }
  CHECK(threw);
  const std::string short_key = temp_dir() + "/short.key";
  std::ofstream(short_key) << "too short";
  CHECK(ThinkingSigner::key_file_problem(short_key).find("at least 32") != std::string::npos);
}

// Two thinking blocks of one reply: each has its own ids, so each comes back as itself. A signature over another
// block's ids (the store's file under those ids holds that block's text) restores from its own text, never as the
// other block.
void case_two_blocks() {
  const std::string dir = temp_dir();
  ThinkingSigner signer(dir);
  const std::vector<uint32_t> second_ids = {40, 1184, 264, 5392, 1618};
  const std::string second = "Now I can call the tool.";
  const std::string sig_a = signer.sign("model-a", kIds, kText);
  const std::string sig_b = signer.sign("model-a", second_ids, second);
  auto r = signer.restore("model-a", sig_a, kText);
  CHECK_EQ(r.kind, Kind::FromIds);
  CHECK_EQ(r.text, kText);
  r = signer.restore("model-a", sig_b, "");
  CHECK_EQ(r.kind, Kind::FromIds);
  CHECK(r.ids == second_ids);
  CHECK_EQ(r.text, second);

  const std::string shared = signer.sign("model-a", kIds, second);   // the first block's ids, the second's text
  CHECK(shared != sig_a);
  r = signer.restore("model-a", shared, second);
  CHECK_EQ(r.kind, Kind::FromText);
  CHECK_EQ(r.text, second);
  CHECK_EQ(signer.restore("model-a", shared, "").kind, Kind::Dropped);   // its text was omitted: nothing holds it
  CHECK_EQ(signer.restore("model-a", sig_a, kText).kind, Kind::FromIds);
}

}  // namespace

int main() {
  case_primitives();
  case_round_trip();
  case_tamper();
  case_missing_entry();
  case_cap_and_unusable();
  case_shared_key();
  case_two_blocks();
  std::puts("thinking_sign_test: ok");
  return 0;
}
