// d1_pass_packed_test - several d1 sequences in one pass (runtime::lfm3::Pass::run over a list): each sequence's
// slot hidden, state rows and logits are bitwise those of its own pass. Eight sequences of 37 to 4,096 rows (a state
// and questions each; whole-vocabulary and asked-id heads) packed in one pass, then the first two and the last three
// alone in pairs and threes, at the bf16 pass and the W8A8 pass. SKIP 77 without the snapshot (or, for w8a8, the
// export).
//
//   d1_pass_packed_test SNAPSHOT bf16|w8a8
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "loader/snapshot.h"
#include "runtime/lfm3/lfm3_pass.h"

namespace {

using runtime::lfm3::Answer;
using runtime::lfm3::Sequence;

// `rows` ids (seeded) with a state of `state` rows and questions of `q` rows each after it; a slot at each question's
// last row, a head row there too (`asked`: three ids a head row), the first `state_rows` rows returned
Sequence make(uint32_t rows, uint32_t state, uint32_t q, bool asked, uint32_t state_rows, uint64_t seed) {
  Sequence s;
  uint64_t r = seed * 0x9E3779B97F4A7C15ull + 7;
  for (uint32_t i = 0; i < rows; ++i) {
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    s.ids.push_back(uint32_t(r % 60000) + 100);
  }
  s.state_len = state;
  s.question.assign(rows, -1);
  for (uint32_t i = state; i < rows; ++i) s.question[i] = int32_t((i - state) / q);
  for (uint32_t i = state; i < rows; ++i)
    if (i + 1 == rows || s.question[i + 1] != s.question[i]) {
      s.slot_rows.push_back(i);
      s.head_rows.push_back(i);
      if (asked) s.head_ids.push_back({uint32_t(seed % 997) + 5, 1000u + uint32_t(i), 70000u - uint32_t(i % 512)});
    }
  s.state_rows = state_rows;
  return s;
}

void same(const Answer& a, const Answer& b, const char* what, size_t i) {
  const auto diff = [&](const std::vector<uint16_t>& x, const std::vector<uint16_t>& y, const char* part) {
    if (x == y) return;
    size_t at = 0;
    while (at < x.size() && at < y.size() && x[at] == y[at]) ++at;
    std::fprintf(stderr, "%s: sequence %zu's %s differ from its own pass's (sizes %zu / %zu, first at %zu)\n", what,
                 i, part, x.size(), y.size(), at);
    std::exit(1);
  };
  diff(a.slot_hidden, b.slot_hidden, "slot hidden");
  diff(a.state_hidden, b.state_hidden, "state rows");
  diff(a.logits, b.logits, "logits");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: d1_pass_packed_test SNAPSHOT bf16|w8a8\n");
    return 2;
  }
  const std::string mode = argv[2];
  std::string snap;
  try {
    snap = loader::resolve_snapshot(argv[1]);
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  l0::Context ctx(0);
  std::unique_ptr<runtime::lfm3::Pass> pass;
  try {
    pass = std::make_unique<runtime::lfm3::Pass>(ctx, snap, mode == "w8a8");
  } catch (const std::exception& e) {
    if (mode != "w8a8") throw;
    std::printf("SKIP: the W8A8 export is not here (%s)\n", e.what());
    return 77;
  }
  // lengths across the attention's row blocks (16 and 8 rows) and key tiles (32, 64), the window of 256 and the
  // conv's 7 taps: sequences that start mid-block and mid-tile
  const std::vector<Sequence> seqs = {
      make(200, 120, 20, false, 0, 1),  make(1100, 900, 40, true, 3, 2),  make(37, 21, 4, true, 0, 3),
      make(4096, 3800, 37, false, 0, 4), make(513, 300, 71, true, 300, 5), make(300, 299, 1, false, 0, 6),
      make(2000, 1500, 100, true, 0, 7), make(64, 32, 16, false, 64, 8),
  };
  std::vector<Answer> alone;
  for (const Sequence& s : seqs) alone.push_back(pass->run(s));
  auto packed = [&](std::vector<size_t> which, const char* what) {
    std::vector<const Sequence*> p;
    for (size_t i : which) p.push_back(&seqs[i]);
    const std::vector<Answer> got = pass->run(p);
    CHECK_EQ(got.size(), which.size());
    for (size_t k = 0; k < which.size(); ++k) same(got[k], alone[which[k]], what, which[k]);
    std::printf("%s: %zu sequences, each bitwise its own pass (%.1f ms the pass)\n", what, which.size(), got[0].ms);
  };
  packed({0, 1, 2, 3, 4, 5, 6, 7}, "eight");
  packed({0, 1}, "two");
  packed({5, 6, 7}, "three");
  packed({7, 2, 0}, "three, short first");
  std::printf("OK (%s)\n", mode.c_str());
  return 0;
}
