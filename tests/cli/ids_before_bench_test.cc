// b70-decode --ids beside --bench, on a mock engine (no GPU needed): the prompt takes the prompt pass under --prefill or
// --prefill-length and the decode step without either, and the engine is reset once after its ids.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "cli/ids_before_bench.h"

namespace {
struct MockEngine {
  std::string calls;
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk) {
    calls += "prefill " + std::to_string(ids.size()) + "/" + std::to_string(chunk) + " ";
  }
  void ingest(const std::vector<uint32_t>& ids) { calls += "ingest " + std::to_string(ids.size()) + " "; }
  template <class F>
  void generate(uint32_t n, F&& on_id) {
    calls += "generate " + std::to_string(n) + " ";
    for (uint32_t i = 0; i < n; ++i) on_id(i);
  }
  double last_tok_per_s() const { return 0.0; }
  void reset() { calls += "reset"; }
};

std::string calls(bool prefill, bool bench_prefills) {
  MockEngine e;
  cli::ids_before_bench(e, {1, 2, 3}, 2, prefill, bench_prefills, 64);
  return e.calls;
}
}  // namespace

int main() {
  CHECK_EQ(calls(false, true), std::string("prefill 3/64 generate 2 reset"));
  CHECK_EQ(calls(true, false), std::string("prefill 3/64 generate 2 reset"));
  CHECK_EQ(calls(true, true), std::string("prefill 3/64 generate 2 reset"));
  CHECK_EQ(calls(false, false), std::string("ingest 3 generate 2 reset"));
  std::printf("ids_before_bench_test: ok\n");
}
