#pragma once
// A test-written n-gram table in ple_int8.py's format.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "loader/qwen4exp_ple_hash.h"
#include "model/qwen4exp.h"
#include "safetensors_writer.h"

namespace qwen4exp_ple_file {

namespace fs = std::filesystem;
using safetensors_writer::Tensor;
using safetensors_writer::Tensors;

template <class T>
Tensor make(const std::string& dtype, std::vector<uint64_t> shape, const std::vector<T>& v) {
  Tensor t{dtype, std::move(shape), std::vector<uint8_t>(v.size() * sizeof(T))};
  std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
  return t;
}

inline uint8_t marker(uint32_t h, uint64_t r, uint32_t i) { return uint8_t((h * 131 + r * 7 + i * 13 + (r >> 8)) & 0xFF); }

// One head for each of `p` (its rows), dim 160, bf16 scales; row r of head h holds marker(h, r, i).
inline void write_file(const fs::path& dir, const std::vector<uint64_t>& p) {
  Tensors ts;
  for (uint32_t h = 0; h < p.size(); ++h) {
    std::vector<uint8_t> q(size_t(p[h]) * 160);
    std::vector<uint16_t> s(p[h]);
    for (uint64_t r = 0; r < p[h]; ++r) {
      for (uint32_t i = 0; i < 160; ++i) q[size_t(r) * 160 + i] = marker(h, r, i);
      s[r] = common::f32_to_bf16(0.25f + float(r % 97) / 128.0f);
    }
    ts["ple.h" + std::to_string(h) + ".q"] = make("I8", {p[h], 160}, q);
    ts["ple.h" + std::to_string(h) + ".s"] = make("BF16", {p[h]}, s);
  }
  const auto i64 = [](const std::vector<uint64_t>& v) {
    std::vector<int64_t> o(v.begin(), v.end());
    return make("I64", {o.size()}, o);
  };
  const model::Qwen4ExpDesc& d = model::qwen4exp();
  const auto m = loader::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed);
  ts["ple.layer_multipliers"] = i64({m.begin(), m.end()});
  ts["ple.ngram_heads_vocab_sizes"] = i64(p);
  ts["ple.ngram_heads_offsets"] = i64(loader::q4_ple_offsets(p));
  safetensors_writer::write_checkpoint(dir, ts, "ple_int8-00001-of-00001.safetensors", {{"rule", "row-int8-spec9"}});
}

}  // namespace qwen4exp_ple_file
