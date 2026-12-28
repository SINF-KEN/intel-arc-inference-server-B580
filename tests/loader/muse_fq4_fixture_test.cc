// Muse Glimmer 1.5's quantised forms across languages: common/fq4.h against tools/oracle/muse_ref.py's own functions
// (the fixture is tools/oracle/muse_fixture.py's), bit for bit - the packed int4 dequant, the per-token int8
// activation (codes, fp16 scale, the bf16 value the GEMM reads) and the 4-bit K/V round trip with K's interleaved
// groups. If this fails, the engine and the golden files disagree about the model's arithmetic.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "common/fq4.h"
#include "loader/safetensors.h"

namespace {

struct Fixture {
  loader::MappedFile f;
  std::vector<std::pair<std::string, loader::TensorInfo>> entries;
  const uint8_t* base = nullptr;

  explicit Fixture(const std::string& path) : f(path), entries(loader::SafetensorsSet::parse_header(f.data(), f.size())) {
    uint64_t hlen = 0;
    std::memcpy(&hlen, f.data(), 8);
    base = f.data() + 8 + hlen;
  }
  template <class T>
  const T* get(const std::string& name, const char* dtype, std::vector<uint64_t> shape) const {
    for (auto& [n, t] : entries)
      if (n == name) {
        if (t.dtype != dtype || t.shape != shape) {
          std::fprintf(stderr, "%s: dtype %s, %zu dims - the fixture is not the one this test reads\n", name.c_str(),
                       t.dtype.c_str(), t.shape.size());
          std::exit(1);
        }
        return reinterpret_cast<const T*>(base + t.begin);
      }
    std::fprintf(stderr, "%s is not in the fixture\n", name.c_str());
    std::exit(1);
  }
};

size_t mismatches = 0;
void same(uint32_t ours, uint32_t theirs, const char* what, size_t row, size_t col) {
  if (ours == theirs) return;
  if (mismatches++ < 10)
    std::fprintf(stderr, "%s [%zu][%zu]: ours 0x%04X, the oracle's 0x%04X\n", what, row, col, ours, theirs);
}

}  // namespace

int main(int argc, char** argv) {
  const Fixture fx(argc > 1 ? argv[1] : "tests/loader/muse_fq4_fixture.safetensors");

  // --- the packed weights -----------------------------------------------------------------
  common::Fq4Packed w;
  w.N = 64;
  w.K = 512;
  w.codes = fx.get<uint8_t>("w.codes", "U8", {64, 256});
  w.scale = fx.get<uint16_t>("w.scale", "F16", {64, 2});
  w.offset = fx.get<uint16_t>("w.offset", "F16", {64, 2});
  const uint16_t* dq = fx.get<uint16_t>("w.dequant", "BF16", {64, 512});
  for (uint32_t n = 0; n < w.N; ++n)
    for (uint32_t k = 0; k < w.K; ++k) same(w.bf16_at(n, k), dq[size_t(n) * w.K + k], "w.dequant", n, k);
  size_t subnormal = 0;
  for (uint32_t i = 0; i < 128; ++i) subnormal += (w.scale[i] & 0x7C00u) == 0;
  CHECK(subnormal > 0);   // the fixture reaches the fp16 subnormal scales f16_to_f32 has to read exactly

  // --- the per-token int8 activations ---------------------------------------------------------
  const uint16_t* x = fx.get<uint16_t>("act.x", "BF16", {10, 300});
  const int8_t* codes = fx.get<int8_t>("act.codes", "I8", {10, 300});
  const uint16_t* scale = fx.get<uint16_t>("act.scale", "F16", {10});
  const uint16_t* value = fx.get<uint16_t>("act.value", "BF16", {10, 300});
  for (size_t r = 0; r < 10; ++r) {
    int8_t c[300];
    const uint16_t s = common::act_int8(x + r * 300, 300, c);
    same(s, scale[r], "act.scale", r, 0);
    for (size_t i = 0; i < 300; ++i) {
      same(uint8_t(c[i]), uint8_t(codes[r * 300 + i]), "act.codes", r, i);
      same(common::act_int8_value(x[r * 300 + i], c[i], s), value[r * 300 + i], "act.value", r, i);
    }
  }
  CHECK_EQ(scale[8], uint16_t(0x0001));        // the zero row: the 2^-24 floor
  CHECK((scale[9] & 0x7C00u) == 0 && scale[9] > 1);   // a subnormal scale above the floor

  // --- the 4-bit K/V of the global layers --------------------------------------------------------
  const uint16_t* k = fx.get<uint16_t>("kv.k", "BF16", {8, 128});
  const uint16_t* kq = fx.get<uint16_t>("kv.k_qdq", "BF16", {8, 128});
  const uint16_t* v = fx.get<uint16_t>("kv.v", "BF16", {8, 128});
  const uint16_t* vq = fx.get<uint16_t>("kv.v_qdq", "BF16", {8, 128});
  for (size_t h = 0; h < 8; ++h) {
    uint16_t ok[128], ov[128];
    common::kv_fq4_qdq_k(k + h * 128, 128, ok);
    common::kv_fq4_qdq_v(v + h * 128, 128, ov);
    for (size_t i = 0; i < 128; ++i) {
      same(ok[i], kq[h * 128 + i], "kv.k_qdq", h, i);
      same(ov[i], vq[h * 128 + i], "kv.v_qdq", h, i);
    }
  }
  // K's groups are the interleaved ones: the half-split order's groups would round head 1 differently
  {
    uint16_t plain[128];
    common::kv_fq4_qdq_v(k + 128, 128, plain);
    CHECK(std::memcmp(plain, kq + 128, sizeof plain) != 0);
  }

  if (mismatches) {
    std::fprintf(stderr, "%zu values differ from the oracle\n", mismatches);
    return 1;
  }
  std::puts("muse_fq4_fixture_test OK (weights, activations and K/V bit-exact)");
  return 0;
}
